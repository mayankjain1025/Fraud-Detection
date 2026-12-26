from src.cost import compute_total_cost


def test_amount_based_rule_cost():
    # Case 1: p=0.10, A=$2000, C_FP=$20 -> should BLOCK. Label=1 (fraud) -> cost = $0
    # Case 2: p=0.10, A=$20,   C_FP=$20 -> should APPROVE. Label=1 (fraud) -> cost = $20
    # Case 3: p=0.90, A=$100,  C_FP=$20 -> should BLOCK. Label=0 (legit) -> cost = $20 (FP)
    p = [0.10, 0.10, 0.90]
    amounts = [2000.0, 20.0, 100.0]
    labels = [1, 1, 0]

    total = compute_total_cost(p, amounts, labels, c_fp=20.0, threshold=None)
    assert total == 40.0