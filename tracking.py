"""Local MLflow experiment tracking and final model logging."""
from contextlib import contextmanager
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "mlruns"
EXPERIMENT_NAME = "churn-pytorch"
MODEL_NAME = "churn-pytorch-model"


def setup_tracking():
    # A local SQLite backend supports Model Registry; logs/artifacts stay in mlruns.
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(RUNS_DIR / 'tracking.db').as_posix()}")
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=(RUNS_DIR / "artifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)


@contextmanager
def start_run(run_name, params):
    setup_tracking()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        yield run


def log_history(history):
    for row in history:
        metrics = {key: float(row[key]) for key in
                   ["train_loss", "val_loss", "val_roc_auc", "val_f1"]}
        mlflow.log_metrics(metrics, step=int(row["epoch"]))


def log_final(model, metrics):
    mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
    model = model.to("cpu").eval()
    input_dim = model.network[0].in_features
    return mlflow.pytorch.log_model(
        model, name="model", registered_model_name=MODEL_NAME,
        code_paths=[str(ROOT / "model.py")],
        input_example=np.zeros((1, input_dim), dtype=np.float32),
    )


def relocate_local_artifact_paths():
    """Rebase only local MLflow artifact paths after copying this project."""
    import sqlite3
    from urllib.parse import unquote, urlsplit

    db = RUNS_DIR / "tracking.db"
    if not db.exists():
        raise FileNotFoundError("No saved tracking.db to relocate.")
    columns = [("experiments", "artifact_location"),
               ("runs", "artifact_uri"),
               ("logged_models", "artifact_location"),
               ("model_versions", "storage_location"),
               ("model_versions", "source")]
    count = 0
    with sqlite3.connect(db) as connection:
        for table, column in columns:
            rows = connection.execute(
                f"SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL"
            ).fetchall()
            for rowid, old in rows:
                # Do not change remote storage or models:/ references.
                parts = urlsplit(old)
                if parts.scheme not in ("", "file") and not (
                    len(parts.scheme) == 1 and old[1:2] == ":"
                ):
                    continue
                path = unquote(parts.path if parts.scheme == "file" else old)
                normalized = path.replace(chr(92), "/")
                if "/mlruns/" not in normalized:
                    continue
                suffix = normalized.rsplit("/mlruns/", 1)[1]
                new_path = (RUNS_DIR / suffix).resolve()
                if not new_path.is_relative_to(RUNS_DIR.resolve()):
                    raise ValueError("Unexpected artifact path outside mlruns")
                new = new_path.as_uri() if parts.scheme == "file" else str(new_path)
                if new != old:
                    connection.execute(
                        f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (new, rowid)
                    )
                    count += 1
    print(f"Updated {count} local artifact paths; experiment metrics unchanged.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--relocate", action="store_true",
                        help="Rebase local artifact paths after moving the project")
    args = parser.parse_args()
    if args.relocate:
        relocate_local_artifact_paths()
    else:
        parser.print_help()
