# Customer Churn Prediction — Streamlit Web App

This is a public-facing Streamlit web app for the telecom Customer Churn Prediction project.

## Before deployment

1. Put the Kaggle Telco Customer Churn CSV in this same folder.
2. Rename the file exactly to: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Keep it next to `app.py`.

The app trains the tuned Random Forest when it starts. Website visitors only fill the form; they do not upload the dataset or run Python.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publish publicly with Streamlit Community Cloud

1. Create/sign in to GitHub.
2. Create a new repository, e.g. `customer-churn-prediction`.
3. Upload `app.py`, `requirements.txt`, `README.md`, and the CSV dataset to the repository.
4. Open https://share.streamlit.io/ and connect your GitHub account.
5. Choose the repository, branch `main`, and main file path `app.py`.
6. Click **Deploy**. Once the deployment finishes, Streamlit gives you a public URL to share.

## Important

- The CSV is required by the app during startup; do not leave it out of the repository unless you change the app to load a model artifact instead.
- Do not upload private customer data. Use the public sample dataset for this academic demo.
- The probability is a model estimate and should not be treated as a guarantee.
