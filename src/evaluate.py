from sklearn.metrics import average_precision_score
from src.cost import compute_total_cost


def evaluate_predictions(y_true, y_prob, amounts, c_fp: float) -> dict:
    pr_auc = float(average_precision_score(y_true, y_prob))
    cost_amount_rule = compute_total_cost(y_prob, amounts, y_true, c_fp, threshold=None)
    return {
        "pr_auc": pr_auc,
        "total_cost": cost_amount_rule,
    }