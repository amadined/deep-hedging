"""
Risk measures for hedging P&L.

All measures are computed on losses L = -P&L, so larger values mean more risk.
VaR_alpha is the alpha-quantile of L, CVaR_alpha (expected shortfall) is the
mean of L over the worst (1 - alpha) fraction of paths.

The entropic risk measure with risk aversion lam > 0 is

    rho_lam = (1 / lam) * log E[exp(lam * L)].

It looks at all outcomes, but large losses count exponentially more. For small
lam it is close to the mean loss, for large lam it approaches the worst loss.
"""

import numpy as np

def var(pnl, alpha=0.95):
    pnl = np.asarray(pnl)
    losses = -pnl
    return np.quantile(losses, alpha)

def cvar(pnl, alpha=0.95):
    pnl = np.asarray(pnl)
    losses = -pnl
    var_value = var(pnl, alpha)
    return np.mean(losses[losses >= var_value])


def summarize(pnl, alpha=0.95):
    """
    returns the mean, standard deviation, VaR and CVaR in one dictionary
    """
    pnl = np.asarray(pnl)
    std = np.std(pnl, ddof=1)
    var_value = var(pnl, alpha)
    cvar_value = cvar(pnl, alpha)
    return dict(mean=np.mean(pnl), std=std, var=var_value, cvar=cvar_value, alpha=alpha)


def entropic_risk(pnl, risk_aversion=1.0):
    """
    Entropic risk of the losses -pnl: (1 / lam) * log mean(exp(lam * losses)).

    Computed with the log-sum-exp trick, so that exp() cannot overflow even
    for large losses or a large risk aversion.

    Input:
        pnl             P&L of each path
        risk_aversion   lam > 0; larger values put more weight on large losses
    Output:
        entropic risk (float); equals -pnl if the P&L is the same on every path
    """
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    losses = -np.asarray(pnl, dtype=float)
    x = risk_aversion * losses
    m = np.max(x)                       # subtract the maximum before exp() to avoid overflow
    return (m + np.log(np.mean(np.exp(x - m)))) / risk_aversion