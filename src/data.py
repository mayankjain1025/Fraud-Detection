import pandas as pd


def load_data(data_dir: str) -> pd.DataFrame:
    trans = pd.read_csv(f"{data_dir}/train_transaction.csv")
    ident = pd.read_csv(f"{data_dir}/train_identity.csv")
    df = trans.merge(ident, on="TransactionID", how="left")

    df["day"] = ((df["TransactionDT"] - df["TransactionDT"].min()) // 86400) + 1
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("category")
    return df


def make_time_split(df: pd.DataFrame, deploy_day: int, delay_days: int, val_days: int = 30):
    """
    Enforces label maturity: no train or validation row can be later than (deploy_day - delay_days).
    """
    mature_cutoff = deploy_day - delay_days
    val_start = mature_cutoff - val_days + 1
    train_end = val_start - 1

    train_df = df[df["day"] <= train_end].copy()
    val_df = df[(df["day"] >= val_start) & (df["day"] <= mature_cutoff)].copy()
    test_df = df[df["day"] >= deploy_day].copy()
    return train_df, val_df, test_df