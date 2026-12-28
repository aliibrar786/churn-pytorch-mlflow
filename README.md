# Customer Churn Prediction: PyTorch + MLflow

A reproducible neural-network classifier for the Telco Customer Churn dataset.
It uses a training-only scikit-learn preprocessor, PyTorch for classification,
Optuna to tune hyperparameters on validation data, MLflow for tracking every trial
and registering the final model, and Streamlit for a browser-based demo.

## Team plan

| Member | Assigned part |
|---|---|
| Ali (Lead) | Repository, merge, Streamlit app, submission |
| Asjad | data.py, model.py, train.py, tuning |
| Rao Abdullah | MLflow, Optuna, tuning |
| Asfand | Test evaluation, plots, README, fresh-clone check |

This is an integrated working draft prepared in Rao's isolated copy of Ali's
repository. The table records the assigned roles, not individual authorship of
this draft. No changes have been pushed to the team's repository.

## Data and methodology

- Source: [IBM Telco Customer Churn sample CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), 7,043 rows.
  The downloaded raw CSV, after converting TotalCharges, dropping customerID,
  and encoding Churn, matched Project 2's cleaned CSV in content and order.
- Stratified 80/20 development/test split, random_state=42; development split
  again into train and validation (4,507 train, 1,127 validation, 1,409 test).
- Pipeline fits imputers, StandardScaler and OneHotEncoder on training data
  only. Training produces 45 input features. The same saved preprocessor is
  used for validation, final test and new customer prediction.
- PyTorch device selection occurs near the top of train.py/tune.py
  (CUDA if available, CPU otherwise). Manual seed 42, feed-forward ChurnNet,
  ReLU, dropout, BCEWithLogitsLoss and Adam. Keep best validation ROC-AUC weights.
- Optuna uses 20 trials of 30 epochs; objective is validation ROC-AUC. Final
  best hyperparameters are retrained; the test split is used once afterward,
  never during tuning.
- MLflow records 20 trial runs and 1 final run, training histories and model
  version 1 in the local registry. SQLite metadata and artifacts are both
  kept inside mlruns/ so the registry works without an external service.

## Reproducing and demonstrating

Tested with Python 3.12 and pinned packages. Use an isolated project
environment; do not change another project's installed Python or packages.

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    python -m pip install -r requirements.txt

The source CSV is placed at data/WA_Fn-UseC_-Telco-Customer-Churn.csv.
To reproduce from raw data in a **new** working directory with an empty
models/, plots/, and mlruns/ folder (do not erase the supplied results):

    python tune.py --trials 20 --epochs 30
    python evaluate_test.py

The supplied evaluation script will not repeat scoring if plots/metrics.json
already exists. The original test set was scored once after tuning completed.

To view the supplied model immediately, without retraining:

    streamlit run app.py

To view the supplied experiment history and registered model after moving this
copy to another computer, close MLflow first and rebase the local artifact paths:

    python tracking.py --relocate
    mlflow ui --backend-store-uri sqlite:///mlruns/tracking.db --host 127.0.0.1 --port 5000

Open http://127.0.0.1:5000 locally; use the churn-pytorch experiment and
churn-pytorch-model version 1. The relocation command only changes local
artifact path references, not any metrics or trained model.

## Results

Best validation ROC-AUC: **0.8505**. Best trial 3:
learning rate 0.0007476, hidden size 128, one hidden layer, dropout 0.1,
batch size 64. Final test results (1,409 held-out rows, threshold 0.5):

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8446 |
| Accuracy | 0.7942 |
| Precision | 0.6438 |
| Recall | 0.5027 |
| F1 | 0.5646 |

Confusion matrix (rows actual, columns predicted): TN 931, FP 104,
FN 186, TP 188. The model ranks churn likelihood well, but at the 0.5
threshold it misses approximately half of actual churners; the threshold
was not optimized on the test set.

![Loss curve](plots/loss_curve.png)

![Confusion matrix](plots/confusion_matrix.png)

See plots/metrics.json, plots/classification_report.txt,
models/tuning_summary.json, and models/training_history.json for the
measured results.

## Files

- data.py: clean, split, train-only preprocessing and DataLoaders.
- model.py: ChurnNet (nn.Module, raw logits).
- train.py: train, evaluate, best validation weights.
- tracking.py: MLflow local experiment/registry helpers.
- tune.py: Optuna objective, final model and registry.
- evaluate_test.py: locked test assessment and plots.
- app.py: interactive Streamlit prediction using the saved model and preprocessor.

Deployment: [Live Streamlit app](https://rao-churn-pytorch.streamlit.app).
The hosted entry point is app.py on the main branch, using requirements.txt.

## Verification status of this draft

The isolated run completed 20/20 Optuna trials and registered the final model.
A fresh local clone using the same pinned test environment verified all 21
finished runs, relocated local artifact references, reloaded the registered
model and matched the saved checkpoint's output. The Streamlit form returned a
sample prediction of 37.7% with no application exception. The held-out test
evaluation guard correctly reused the recorded results instead of scoring twice.
MLflow's local server health endpoint returned HTTP 200.

Verified on Windows with Python 3.15: pip check reported no broken requirements,
the local Streamlit app returned 37.7% for the same fictional customer as the
public deployment, and MLflow showed 21 finished runs and model version 1 READY.
The actual laptop UI screenshots are included below.

![MLflow training runs](plots/mlflow_training_runs.png)

![MLflow registered model version 1](plots/mlflow_model_registry.png)
## Windows laptop setup (Python 3.15)

For a laptop already using Python 3.15, run from the repository folder:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements-py315.txt
    .venv\Scripts\python.exe -m streamlit run app.py

The Streamlit Community Cloud app continues to use the tested Python 3.12
requirements in requirements.txt. Python 3.15 uses the separate pinned file.

The original model weights and final held-out evaluation are unchanged.
The preprocessor for scikit-learn 1.10.0 was re-fitted on the identical
4,507 training rows. All 45 feature names/order and float32 transformations
matched the original exactly on all 4,507 training and 1,127 validation rows
(maximum absolute difference: 0.0). The app and data pipeline automatically
select the appropriate fitted artifact for Python 3.15. No test labels were
used in the compatibility check, and test metrics were not recomputed.
