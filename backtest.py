"""
EXPERIMENTER AGENT.
Takes a position (1/0 for each day) and computes how much the strategy would have earned.
The main safeguard here: DO NOT peek into the future (no lookahead).
"""
import numpy as np

# crypto trades 365 days a year -> this is how we annualize the daily numbers
DAYS_PER_YEAR = 365

def strategy_returns(position, daily_return):
    """
    position[t]      = the decision made at the end of day t (based on day t's data).
    daily_return[t]  = the market's return over day t.

    A decision made TODAY can only earn TOMORROW.
    So we shift the position 1 day forward: position.shift(1).
    This is precisely the safeguard against "peeking into the future".
    """
    return position.shift(1) * daily_return

def sharpe(returns):
    """
    Sharpe ratio: average return / dispersion (risk), annualized.
    Roughly: "how much profit per unit of stress". Higher = better.
    This is fairer than plain PnL: it accounts for risk, not just profit.
    """
    r = returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return (r.mean() / r.std()) * np.sqrt(DAYS_PER_YEAR)

def total_return(returns):
    """Total return over the whole period (how many times capital grew, minus 1)."""
    r = returns.dropna()
    return float((1 + r).prod() - 1)
