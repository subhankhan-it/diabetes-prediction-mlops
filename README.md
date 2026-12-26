# Diabetes Prediction System Using Machine Learning and MLOps

University project. It estimates diabetes risk for adults. **It is not a medical diagnosis.**

- App: https://diabetes-prediction-mlops-eodufzntekm6s3dzenx7tm.streamlit.app
- API: https://diabetes-mlops-api.onrender.com/docs (free server, the first request can take about a minute)

## Data
NHANES 2009-2012 (US health survey): 4,653 adults aged 20+ after removing repeated people, 2,395 women and
2,258 men, 11.7% with diabetes. The label is a self-reported doctor diagnosis.

## Model
Logistic Regression, KNN and Decision Tree were compared with 5-fold cross-validation (ROC-AUC).
Logistic Regression was selected. Test set: ROC-AUC 0.806, recall 0.532, precision 0.343, F1 0.417, accuracy 0.826.

## Run it locally
    conda create -n diabetes-mlops python=3.14
    conda activate diabetes-mlops
    pip install -r requirements.txt pytest httpx
    python -m pytest
    uvicorn api:app
    streamlit run app.py

## Maintenance
- Monitoring: `python monitor.py` shows prediction statistics and data drift (alert when PSI is above 0.2).
- Retraining: runs monthly, when the data changes, or by hand in GitHub Actions. A new model is accepted only
  if its test ROC-AUC is at least 0.75 and better than the current model.
- Versions: code and models in Git, experiments and model registry in MLflow.
- Rollback: `git revert` the model commit and push, or choose an older deploy in Render.

## Limits and responsible use
- The model misses about half of the people with diabetes (recall 0.532). Never use it to rule out diabetes.
- The data is from the USA, so results may differ for other populations.
- There is no blood glucose input, and some features are self-reported.
- Do not enter names or other personal details. The API logs only the health values that are entered.
- The free server deletes its logs when it restarts, so long-term monitoring needs a database.
