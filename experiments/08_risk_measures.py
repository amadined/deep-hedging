"""Experiment 08: training the deep hedger with different risk measures.

All earlier networks minimise CVaR 95%: the mean loss on the worst 5% of
paths. The risk measure is a choice of the hedger. This experiment trains the
same network (scaled inputs, cost 0.5%, N = 30, seed 0) with

  - CVaR at the levels 90%, 95% and 99% (how far into the tail it looks),
  - the entropic risk measure (1 / lam) * log E[exp(lam * loss)] with risk
    aversions lam = 0.1, 0.3, 1, 3, 10 (small lam: close to the mean loss,
    large lam: close to the worst loss).

Every network is evaluated on the same test paths with every risk measure.
If the training works, each network should be (close to) the best in the
measure it was trained for. The trade-off between the average loss and the
tail risk is compared with the classical strategies (delta, Leland and
Whalley-Wilmott with several risk aversions).

The CVaR 95% network is the seed 0 network of experiment 07
(models/scaled/), the others are saved in models/risk/ and reused on later
runs.

Run from the repository root:
    python experiments/08_risk_measures.py

Saves figures/risk_measures_tradeoff.png and figures/risk_measures_matrix.png,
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
from deep_hedging.black_scholes import call_price
from deep_hedging.deep_hedger import DeepHedger, deep_hedge_strategy, train_hedger
from deep_hedging.hedging import hedge_pnl, turnover
from deep_hedging.models.gbm import simulate_gbm
from deep_hedging.monte_carlo import call_payoff
from deep_hedging.risk import cvar, entropic_risk

# Option, market and training settings (same as experiments 04, 06 and 07)
S0, K, T, R, SIGMA = 100, 100, 30 / 252, 0.0, 0.2
N_STEPS = 30
COST = 0.005
N_ITERS = 1500
BATCH_SIZE = 10_000
SEED = 0

# Evaluation (same test paths as experiments 03-07)
N_TEST, TEST_SEED = 50_000, 2
WW_RISK_AVERSIONS = [0.3, 1, 3, 10, 30, 100]

# Training objectives: (risk measure, parameter)
OBJECTIVES = [("cvar", 0.90), ("cvar", 0.95), ("cvar", 0.99),
              ("entropic", 0.1), ("entropic", 0.3), ("entropic", 1.0),
              ("entropic", 3.0), ("entropic", 10.0)]

FIGURES = Path("figures")
MODELS = Path("models")


def label(objective):
    measure, param = objective
    if measure == "cvar":
        return f"CVaR {param:.0%}"
    return f"entropic λ={param:g}"


def risk(pnl, objective):
    """Value of the risk measure `objective` for the P&Ls pnl."""
    measure, param = objective
    if measure == "cvar":
        return cvar(pnl, param)
    return entropic_risk(pnl, param)


def model_file(objective):
    measure, param = objective
    if objective == ("cvar", 0.95):
        return MODELS / "scaled" / f"deep_hedger_cost{COST}_seed{SEED}.pt"   # experiment 07
    return MODELS / "risk" / f"deep_hedger_cost{COST}_{measure}{param:g}.pt"


def get_model(objective):
    """Load a trained deep hedger, or train and save it."""
    path = model_file(objective)
    if path.exists():
        model = DeepHedger(K, T, scaled_inputs=True)
        model.load_state_dict(torch.load(path))
        return model

    measure, param = objective
    print(f"Training deep hedger with {label(objective)} ...")
    kwargs = {"alpha": param} if measure == "cvar" else {"risk_aversion": param}
    model, _ = train_hedger(K, T, SIGMA, COST, N_STEPS, s0=S0, r=R, n_iters=N_ITERS,
                            batch_size=BATCH_SIZE, seed=SEED, print_every=0,
                            scaled_inputs=True, risk_measure=measure, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def main():
    p0 = call_price(S0, K, T, R, SIGMA)
    paths = simulate_gbm(S0, R, SIGMA, T, N_STEPS, N_TEST, seed=TEST_SEED)
    payoff = call_payoff(paths[:, -1], K)

    # --- Strategies -----------------------------------------------------
    deep = {}         # deep[objective] = (pnl, turnover per path)
    for objective in OBJECTIVES:
        d = deep_hedge_strategy(get_model(objective), paths)
        deep[objective] = (hedge_pnl(paths, d, payoff, p0, COST), turnover(d))

    classical = {}    # classical[name] = (pnl, turnover per path)
    d = bs_delta_strategy(paths, K, T, R, SIGMA)
    classical["Delta"] = (hedge_pnl(paths, d, payoff, p0, COST), turnover(d))
    d = leland_strategy(paths, K, T, R, SIGMA, COST)
    classical["Leland"] = (hedge_pnl(paths, d, payoff, p0, COST), turnover(d))
    for ra in WW_RISK_AVERSIONS:
        d = whalley_wilmott_strategy(paths, K, T, R, SIGMA, COST, ra)
        classical[f"WW γ={ra:g}"] = (hedge_pnl(paths, d, payoff, p0, COST), turnover(d))
    classical["No hedge"] = (p0 - payoff, np.zeros(N_TEST))

    # --- Table 1: every network evaluated with every risk measure ---------
    matrix = np.array([[risk(deep[train][0], evaluate) for evaluate in OBJECTIVES]
                       for train in OBJECTIVES])
    best_row = matrix.argmin(axis=0)

    print(f"\nEvery network (rows: trained with) evaluated with every risk measure "
          f"(columns) on the test paths, cost {COST:.1%}. Bold: best in the column.")
    print("| Trained with | " + " | ".join(label(o) for o in OBJECTIVES) + " |")
    print("|---|" + "---|" * len(OBJECTIVES))
    for i, train in enumerate(OBJECTIVES):
        cells = [f"**{matrix[i, j]:.3f}**" if best_row[j] == i else f"{matrix[i, j]:.3f}"
                 for j in range(len(OBJECTIVES))]
        print(f"| {label(train)} | " + " | ".join(cells) + " |")

    # --- Table 2: summary of all strategies ------------------------------
    def row(name, pnl, trades):
        return (f"| {name} | {pnl.mean():.3f} | {pnl.std(ddof=1):.3f} | {cvar(pnl, 0.95):.3f} "
                f"| {cvar(pnl, 0.99):.3f} | {entropic_risk(pnl, 1.0):.3f} | {trades.mean():.2f} |")

    print(f"\nAll strategies on the test paths, cost {COST:.1%}")
    print("| Strategy | Mean P&L | Std P&L | CVaR 95% | CVaR 99% | Entropic λ=1 | Turnover |")
    print("|---|---|---|---|---|---|---|")
    for objective in OBJECTIVES:
        print(row(f"Deep, {label(objective)}", *deep[objective]))
    for name, (pnl, trades) in classical.items():
        print(row(name, pnl, trades))

    FIGURES.mkdir(exist_ok=True)
    cvar_color = {0.90: "#f4a582", 0.95: "#d6604d", 0.99: "#67001f"}
    ent_colors = plt.cm.Blues(np.linspace(0.35, 1.0, 5))
    color = {o: cvar_color[o[1]] for o in OBJECTIVES if o[0] == "cvar"}
    color.update({o: c for o, c in zip([o for o in OBJECTIVES if o[0] == "entropic"], ent_colors)})

    # --- Figure 1: trade-off between average loss and tail risk ------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    ax = axes[0]
    ww = [k for k in classical if k.startswith("WW")]
    ax.plot([-classical[k][0].mean() for k in ww], [cvar(classical[k][0], 0.99) for k in ww],
            "o-", color="tab:gray", label="Whalley-Wilmott, γ = 0.3 … 100")
    for name, marker in [("Delta", "s"), ("Leland", "D")]:
        pnl = classical[name][0]
        ax.scatter(-pnl.mean(), cvar(pnl, 0.99), marker=marker, s=60, color="black",
                   zorder=3, label=name)
    for objective in OBJECTIVES:
        pnl = deep[objective][0]
        ax.scatter(-pnl.mean(), cvar(pnl, 0.99), s=70, color=color[objective],
                   edgecolor="black", zorder=4, label=f"deep, {label(objective)}")
    # The entropic lam = 0.1 network hardly hedges; its CVaR is far above the others
    y_max = 4.6
    for objective in OBJECTIVES:
        pnl = deep[objective][0]
        if cvar(pnl, 0.99) > y_max:
            ax.annotate(f"{label(objective)}: CVaR 99% = {cvar(pnl, 0.99):.1f}",
                        xy=(-pnl.mean(), y_max - 0.03), xytext=(-pnl.mean() + 0.02, y_max - 0.7),
                        fontsize=8, arrowprops={"arrowstyle": "->"})
    ax.set_ylim(2.2, y_max)
    ax.set_xlabel("mean loss  (−mean P&L)")
    ax.set_ylabel("CVaR 99% of loss")
    ax.set_title("Average loss vs tail risk")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)

    ax = axes[1]
    bins = np.linspace(-7.0, 3.0, 201)
    for objective in [("entropic", 0.3), ("entropic", 1.0), ("cvar", 0.95), ("cvar", 0.99)]:
        ax.hist(deep[objective][0], bins=bins, histtype="step", linewidth=1.6,
                color=color[objective], label=f"deep, {label(objective)}")
    ax.set_yscale("log")
    ax.set_xlabel("P&L")
    ax.set_ylabel("number of paths (log scale)")
    ax.set_title("P&L distributions")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    names = [label(o) for o in OBJECTIVES]
    values = [deep[o][1].mean() for o in OBJECTIVES]
    ax.barh(names, values, color=[color[o] for o in OBJECTIVES], edgecolor="black")
    for name, ls in [("Delta", "-"), ("Leland", "--")]:
        ax.axvline(classical[name][1].mean(), color="black", linestyle=ls, linewidth=1.2,
                   label=f"{name}")
    ax.invert_yaxis()
    ax.set_xlabel("mean turnover (shares traded per path)")
    ax.set_title("Trading volume")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"Deep hedgers trained with different risk measures (cost {COST:.1%}, "
                 f"N = 30, same test paths)")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_measures_tradeoff.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: evaluation matrix --------------------------------------
    # Relative excess over the best network in each column, in percent
    excess = 100 * (matrix / matrix.min(axis=0) - 1)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(excess, cmap="Reds", vmin=0, vmax=min(25, excess.max()))
    for i in range(len(OBJECTIVES)):
        for j in range(len(OBJECTIVES)):
            text = f"{matrix[i, j]:.2f}\n+{excess[i, j]:.1f}%" if excess[i, j] > 0.05 else \
                f"{matrix[i, j]:.2f}\nbest"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5,
                    color="white" if excess[i, j] > 15 else "black",
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(OBJECTIVES)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticks(range(len(OBJECTIVES)))
    ax.set_yticklabels(names)
    ax.set_xlabel("evaluated with")
    ax.set_ylabel("trained with")
    ax.set_title("Risk of each network under each risk measure\n"
                 "(colour: % above the best network in the column)")
    fig.colorbar(im, ax=ax, label="% above column minimum")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_measures_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved figures to {FIGURES}/")


if __name__ == "__main__":
    main()
