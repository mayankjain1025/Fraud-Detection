import pandas as pd
from src.data import make_time_split


def test_no_immature_labels_in_train_or_val():
    # Synthetic 182-day dataset
    df = pd.DataFrame({"day": list(range(1, 183)), "isFraud": [0] * 182})

    deploy_day = 153
    for delay_days in [14, 30, 60]:
        train_df, val_df, test_df = make_time_split(df, deploy_day=deploy_day, delay_days=delay_days)
        max_allowed_day = deploy_day - delay_days

        assert train_df["day"].max() <= max_allowed_day, (
            f"Leakage! Train max day {train_df['day'].max()} > {max_allowed_day} for D={delay_days}"
        )
        assert val_df["day"].max() <= max_allowed_day, (
            f"Leakage! Val max day {val_df['day'].max()} > {max_allowed_day} for D={delay_days}"
        )
        assert train_df["day"].max() < val_df["day"].min(), "Train and Val overlap!"
        assert test_df["day"].min() >= deploy_day, "Test starts before deploy_day!"