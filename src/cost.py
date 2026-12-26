import numpy as np


def _validate_inputs(p, amounts, labels, c_fp):
    p = np.asarray(p, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if not (len(p) == len(amounts) == len(labels)):
        raise ValueError("p, amounts, and labels must have the same length.")
    if c_fp < 0:
        raise ValueError("c_fp must be non-negative.")
    return p, amounts, labels


def block_decisions(p, amounts, c_fp, threshold=None):
    """
    Returns boolean array (True = block, False = approve).
    If threshold is None, uses the expected-cost optimal rule:
        block when p * amount > (1 - p) * c_fp
    (equivalent to p > c_fp / (amount + c_fp), without divide-by-zero risk).
    """
    p = np.asarray(p, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    if threshold is None:
        return (p * amounts) > ((1.0 - p) * c_fp)
    return p >= threshold


def compute_total_cost(p, amounts, labels, c_fp, threshold=None, return_breakdown=False):
    """
    Core cost function:
        Total Cost = sum(missed fraud amounts) + FP_count * c_fp

    Note: If you later want to add manual review cost (C_review * blocked_count),
    add it as an optional argument.
    """
    p, amounts, labels = _validate_inputs(p, amounts, labels, c_fp)
    blocked = block_decisions(p, amounts, c_fp, threshold=threshold)

    fn_mask = (labels == 1) & (~blocked)
    fp_mask = (labels == 0) & blocked

    missed_fraud_cost = float(amounts[fn_mask].sum())
    fp_cost = float(fp_mask.sum() * c_fp)
    total = missed_fraud_cost + fp_cost

    if not return_breakdown:
        return total

    return {
        "total_cost": total,
        "missed_fraud_cost": missed_fraud_cost,
        "fp_cost": fp_cost,
        "blocked_count": int(blocked.sum()),
        "block_rate": float(blocked.mean()),
        "fp_count": int(fp_mask.sum()),
        "fn_count": int(fn_mask.sum()),
    }
