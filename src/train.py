import subprocess
import yaml
import mlflow
import lightgbm as lgb

from src.data import load_data, make_time_split
from src.evaluate import evaluate_predictions


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "uncommitted"


def main():
    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    df = load_data(cfg["data_dir"])
    train_df, val_df, _ = make_time_split(
        df,
        deploy_day=cfg["deploy_day"],
        delay_days=cfg["delay_days"],
        val_days=cfg["val_days"],
    )

    exclude = {"TransactionID", "TransactionDT", "isFraud", "day"}
    features = [c for c in df.columns if c not in exclude]

    mlflow.set_experiment(cfg["experiment_name"])
    git_commit = get_git_commit()

    for seed in cfg["seeds"]:
        with mlflow.start_run(run_name=f"D{cfg['delay_days']}_seed{seed}"):
            model = lgb.LGBMClassifier(
                **cfg["model_params"],
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                train_df[features],
                train_df["isFraud"],
                eval_set=[(val_df[features], val_df["isFraud"])],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )

            val_preds = model.predict_proba(val_df[features])[:, 1]
            metrics = evaluate_predictions(
                val_df["isFraud"].values,
                val_preds,
                val_df["TransactionAmt"].values,
                c_fp=cfg["c_fp"],
            )

            # Log required parameters, metrics, and Git commit
            mlflow.log_params({
                "D": cfg["delay_days"],
                "seed": seed,
                "C_FP": cfg["c_fp"],
                "deploy_day": cfg["deploy_day"],
                "best_iteration": model.best_iteration_,
                "git_commit": git_commit,
            })
            mlflow.log_metrics({
                "val_pr_auc": metrics["pr_auc"],
                "val_total_cost": metrics["total_cost"],
            })

            print(
                f"Seed {seed} | PR-AUC: {metrics['pr_auc']:.6f} | "
                f"Cost: ${metrics['total_cost']:,.2f} | Commit: {git_commit}"
            )


if __name__ == "__main__":
    main()