"""Experiment 07: better network inputs near maturity.

The deep hedger of experiment 04 uses the inputs log(S/K) and the time to
maturity tau. Close to maturity the Black-Scholes delta becomes almost a step
function of log(S/K), which a small network represents badly: its hedge was
too flat on the last days.

The Black-Scholes delta depends on S and tau almost only through
log(S/K) / sqrt(tau). This experiment trains networks with the scaled inputs
log(S/K) / sqrt(tau) and tau / T (scaled_inputs=True) and compares them with
the basic networks of experiment 06, for the same 5 training seeds and on the
same test paths.

The basic networks are loaded from experiments 04 and 06 (models/ and
models/seeds/) or trained if missing. The scaled networks are saved in
models/scaled/ and reused on later runs.

Run from the repository root:
    python experiments/07_scaled_inputs.py

Saves figures/scaled_inputs_cvar.png and figures/scaled_inputs_delta.png,
and prints Markdown tables.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.baselines import (
    bs_delta_strategy,
    leland_strategy,
    whalley_wilmott_strategy,
)
from deep_hedging.black_scholes import call_delta, call_price
from deep_hedging.deep_hedger import DeepHedger, deep_hedge_strategy, train_hedger
from deep_hedging.hedging import hedge_pnl
from deep_hedging.models.gbm import simulate_gbm
from deep_hedging.monte_carlo import call_payoff
from deep_hedging.risk import cvar

# Option, market and training settings (same as experiments 04 and 06)
S0, K, T, R, SIGMA = 100, 100, 30 / 252, 0.0, 0.2
N_STEPS = 30
COSTS = [0.0, 0.001, 0.005]
ALPHA = 0.95
N_ITERS = 1500
BATCH_SIZE = 10_000
SEEDS = [0, 1, 2, 3, 4]

# Evaluation (same test paths as experiments 03, 04 and 06)
N_TEST, TEST_SEED = 50_000, 2
N_WW_TRAIN, WW_TRAIN_SEED = 20_000, 1
RISK_AVERSIONS = [0.3, 1, 3, 10, 30, 100]

VARIANTS = ["basic", "scaled"]
LABELS = {"basic": "basic inputs: log(S/K), τ",
          "scaled": "scaled inputs: log(S/K)/√τ, τ/T"}
FIGURES = Path("figures")
MODELS = Path("models")


def model_file(variant, cost, seed):
    if variant == "basic":
        if seed == 0:
            return MODELS / f"deep_hedger_cost{cost}.pt"                  # experiment 04
        return MODELS / "seeds" / f"deep_hedger_cost{cost}_seed{seed}.pt"   # experiment 06
    return MODELS / "scaled" / f"deep_hedger_cost{cost}_seed{seed}.pt"


def get_model(variant, cost, seed):
    """Load a trained deep hedger, or train and save it."""
    scaled = variant == "scaled"
    path = model_file(variant, cost, seed)
    if path.exists():
        model = DeepHedger(K, T, scaled_inputs=scaled)
        model.load_state_dict(torch.load(path))
        return model

    print(f"Training deep hedger: {variant} inputs, cost {cost:.1%}, seed {seed} ...")
    model, _ = train_hedger(K, T, SIGMA, cost, N_STEPS, s0=S0, r=R, n_iters=N_ITERS,
                            batch_size=BATCH_SIZE, seed=seed, print_every=0,
                            scaled_inputs=scaled)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def best_classical(cost, p0, paths, payoff):
    """Name and CVaR of the best classical strategy on the test paths."""
    if cost == 0.0:
        ra = 1.0  # without costs the band has width 0, any value works
    else:
        train = simulate_gbm(S0, R, SIGMA, T, N_STEPS, N_WW_TRAIN, seed=WW_TRAIN_SEED)
        train_payoff = call_payoff(train[:, -1], K)
        cvars = [cvar(hedge_pnl(train, whalley_wilmott_strategy(train, K, T, R, SIGMA, cost, a),
                                train_payoff, p0, cost), ALPHA)
                 for a in RISK_AVERSIONS]
        ra = RISK_AVERSIONS[int(np.argmin(cvars))]
    strategies = {
        "Delta": bs_delta_strategy(paths, K, T, R, SIGMA),
        "Leland": leland_strategy(paths, K, T, R, SIGMA, cost),
        "Whalley-Wilmott": whalley_wilmott_strategy(paths, K, T, R, SIGMA, cost, ra),
    }
    values = {name: cvar(hedge_pnl(paths, d, payoff, p0, cost), ALPHA)
              for name, d in strategies.items()}
    best = min(values, key=values.get)
    return best, values[best]


def main():
    p0 = call_price(S0, K, T, R, SIGMA)
    paths = simulate_gbm(S0, R, SIGMA, T, N_STEPS, N_TEST, seed=TEST_SEED)
    payoff = call_payoff(paths[:, -1], K)
    tau = T - np.arange(N_STEPS) * T / N_STEPS
    bs_deltas = call_delta(paths[:, :-1], K, tau, R, SIGMA)

    results = {}     # results[variant][cost] = array of CVaRs, one per seed
    last_gap = {}    # last_gap[variant] = mean |deep - BS delta| on the last day, no costs, per seed
    classical = {}   # classical[cost] = (name, CVaR) of the best classical strategy
    deltas_seed0 = {}

    for variant in VARIANTS:
        results[variant] = {}
        for cost in COSTS:
            cvars = []
            for seed in SEEDS:
                d = deep_hedge_strategy(get_model(variant, cost, seed), paths)
                cvars.append(cvar(hedge_pnl(paths, d, payoff, p0, cost), ALPHA))
                if cost == 0.0:
                    last_gap.setdefault(variant, []).append(np.abs(d[:, -1] - bs_deltas[:, -1]).mean())
                    if seed == 0:
                        deltas_seed0[variant] = d
            results[variant][cost] = np.array(cvars)
    for cost in COSTS:
        classical[cost] = best_classical(cost, p0, paths, payoff)

    # --- Tables ---------------------------------------------------------
    print(f"\nCVaR {ALPHA:.0%} on the test paths, mean ± std over {len(SEEDS)} training seeds")
    print("| Cost | Basic inputs | Scaled inputs | Seeds where scaled is better | Best classical |")
    print("|---|---|---|---|---|")
    for cost in COSTS:
        b, s = results["basic"][cost], results["scaled"][cost]
        name, value = classical[cost]
        print(f"| {cost:.1%} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | {s.mean():.3f} ± {s.std(ddof=1):.3f} "
              f"| {int(np.sum(s < b))} of {len(SEEDS)} | {name} {value:.3f} |")

    print("\nMean |deep hedge − BS delta| on the last day (no costs)")
    print("| Inputs | " + " | ".join(f"Seed {s}" for s in SEEDS) + " | Mean |")
    print("|---|" + "---|" * (len(SEEDS) + 1))
    for variant in VARIANTS:
        gaps = np.array(last_gap[variant])
        print(f"| {variant} | " + " | ".join(f"{g:.3f}" for g in gaps) + f" | {gaps.mean():.3f} |")

    FIGURES.mkdir(exist_ok=True)
    colors = {"basic": "tab:gray", "scaled": "tab:red"}

    # --- Figure 1: CVaR per seed, basic vs scaled -----------------------
    fig, axes = plt.subplots(1, len(COSTS), figsize=(14, 4.5))
    x = np.arange(len(SEEDS))
    for ax, cost in zip(axes, COSTS):
        for i, variant in enumerate(VARIANTS):
            ax.scatter(x + (i - 0.5) * 0.15, results[variant][cost], color=colors[variant],
                       zorder=3, label=LABELS[variant])
            ax.axhline(results[variant][cost].mean(), color=colors[variant], linestyle="--",
                       linewidth=1)
        name, value = classical[cost]
        ax.axhline(value, color="tab:blue", linewidth=1.5, label="best classical strategy")
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in SEEDS])
        ax.set_xlabel("training seed")
        ax.set_title(f"cost {cost:.1%} (best classical: {name})")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel(f"CVaR {ALPHA:.0%} of loss")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle("Basic vs scaled network inputs (dashed: mean over seeds; N = 30, same test paths)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "scaled_inputs_cvar.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: learned hedge vs BS delta, no costs, seed 0 ------------
    steps = [0, 15, 29]
    s_grid = np.linspace(85, 115, 200)
    dt = T / N_STEPS
    fig, axes = plt.subplots(2, len(steps), figsize=(13, 7), sharex=True, sharey=True)
    for row, variant in enumerate(VARIANTS):
        for col, j in enumerate(steps):
            ax = axes[row, col]
            ax.scatter(paths[:2000, j], deltas_seed0[variant][:2000, j], s=3, alpha=0.4,
                       color=colors[variant], label="deep hedge (test paths)")
            ax.plot(s_grid, call_delta(s_grid, K, T - j * dt, R, SIGMA), color="black",
                    linewidth=1.2, label="Black-Scholes delta")
            ax.set_xlim(85, 115)
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.set_title(f"day {j}, {(T - j * dt) * 252:.0f} days to maturity")
            if row == 1:
                ax.set_xlabel("stock price S")
            if col == 0:
                ax.set_ylabel(f"{variant} inputs\nposition (shares)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Learned hedge vs Black-Scholes delta without costs (seed 0)")
    fig.tight_layout()
    fig.savefig(FIGURES / "scaled_inputs_delta.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved figures to {FIGURES}/")


if __name__ == "__main__":
    main()
