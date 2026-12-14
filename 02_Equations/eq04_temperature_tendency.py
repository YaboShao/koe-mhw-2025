"""§2.3 · Equation (4) · Change in mixed-layer mean potential temperature."""


def centered_tendency(previous, following):
    """[T_ML(t + 1 day) − T_ML(t − 1 day)] / 2, in °C per day.

    Each T_ML uses the mixed-layer depth for its own day. The separate
    one-sided endpoint choices are explicit in daily_budget.py.
    """
    return (following - previous) / 2.0
