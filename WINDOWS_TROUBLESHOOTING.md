\# Windows Local Execution and Troubleshooting



\## Local verification



Tested the project locally on Windows using Python 3.14.



\- Successfully launched the Streamlit prediction application.

\- Verified a sample customer churn probability of 37.7%.

\- Recovered the original MLflow experiment history.

\- Verified 20 hyperparameter tuning trials and one final model run.

\- Confirmed the registered model version 1 appears in MLflow.



\## Running the Streamlit application



```cmd

py -m streamlit run app.py --server.port 8503

```



Open http://localhost:8503 in the browser.



\## Resolving MLflow port conflicts



If port 5000 is already occupied, use port 5001 with a single worker.



```cmd

py -m mlflow ui --backend-store-uri sqlite:///mlruns/tracking.db --port 5001 --workers 1

```



Open http://127.0.0.1:5001.



\## Resolving missing experiments



Starting MLflow without specifying the backend store may create a new mlflow.db database containing only the Default experiment.



Use the original mlruns/tracking.db database to recover the existing experiment history without retraining the model.



Select Model training, open Experiments, and select churn-pytorch.



\## Verification results



\- Total MLflow runs: 21

\- Hyperparameter tuning trials: 20

\- Final model run: 1

\- Best validation ROC-AUC: approximately 0.8505

\- Registered model: churn-pytorch-model, version 1



Registered model artifact loading has not yet been verified on this laptop.



Local verification and troubleshooting documented by Asjad Rauf.

