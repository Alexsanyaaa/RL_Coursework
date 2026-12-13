"""Bounded local replay of daily policies with a causal stock-allocation guard."""
import numpy as np
NORMAL_FLOOR = .90
BEAR_FLOOR = .60
HOLD_TOLERANCE = .015


def is_bear(reference, i):
    """Both past 20 and 60 session basket returns are negative at signal close."""
    if i < 60:
        return False
    return bool(np.sum(reference[i-19:i+1]) < 0 and np.sum(reference[i-59:i+1]) < 0)


def guarded_target(current, proposal, desired, bearish):
    """Enforce the target floor even if the learned controller chooses hold.

    No synthetic fill: callers still execute at the next tradable open with lots.
    """
    current = np.asarray(current, float)
    proposal = np.asarray(proposal, float)
    floor = BEAR_FLOOR if bearish else NORMAL_FLOOR
    target = current.copy() if desired is None else np.asarray(desired, float).copy()
    if target.shape != proposal.shape or not np.isfinite(target).all():
        raise ValueError('Invalid target')
    target[-1] = 0.
    stock = float(target[:-1].sum())
    # A hold with small lot/price deviations does not trigger daily top-ups.
    if desired is None and stock >= floor - HOLD_TOLERANCE:
        return None, False, floor
    if stock < floor and proposal[:-1].sum() > 1e-12:
        target[:-1] += (floor-stock) * proposal[:-1] / proposal[:-1].sum()
        return target, True, floor
    return (None if desired is None else target), False, floor
