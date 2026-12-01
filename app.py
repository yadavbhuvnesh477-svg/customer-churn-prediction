st.title("Customer Churn Prediction")
st.subheader("Telecom Customer Churn Prediction System")
st.write("Created by: Bhuvnesh Yadav")
st.write("BCA 5th Semester")
st.write("Machine Learning Project")
st.write("This application predicts the churn risk of telecom customers.")
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="ConnectTel | Churn Predictor", page_icon="📡", layout="wide")

st.markdown("""
<style>
.main {background: #f5f7fb;}
.block-container {padding-top: 2rem; max-width: 1120px;}
.hero {padding: 28px 32px; border-radius: 22px; background: linear-gradient(120deg,#102a43,#176b87); color:white; margin-bottom: 22px;}
.hero h1 {font-size: 2.2rem; margin: 0 0 8px 0; color:white;}
.hero p {font-size: 1.05rem; opacity: .92; margin:0;}
.metric-card {padding: 18px; border-radius: 16px; background:white; border:1px solid #e6ebf2;}
.result {padding: 22px; border-radius: 18px; background:white; border:1px solid #e6ebf2;}
.small-note {color:#627184; font-size:.9rem;}
</style>
<div class="hero">
<h1>📡 Customer Churn Prediction</h1>
<p>ConnectTel • Machine Learning powered customer retention insights</p>
</div>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

@st.cache_resource(show_spinner="Preparing the churn prediction model...")
def train_model(csv_path: str):
    data = pd.read_csv(csv_path)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    data = data.drop(columns=["customerID"], errors="ignore")
    y = data["Churn"].map({"Yes": 1, "No": 0})
    X = pd.get_dummies(data.drop(columns=["Churn"]), drop_first=True).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=2,
        min_samples_split=5, random_state=42
    )
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return model, list(X.columns), auc

if not DATA_PATH.exists():
    st.error("Dataset file is missing from the app folder.")
    st.markdown("**Setup needed:** Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` beside `app.py`, then redeploy.")
    st.info("The dataset is used by the app to train the model. Website visitors will not need to upload it.")
    st.stop()

try:
    model, feature_columns, test_auc = train_model(str(DATA_PATH))
except Exception as e:
    st.error(f"Could not prepare the model: {e}")
    st.stop()

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Dataset records", "7,043")
with m2:
    st.metric("Model", "Tuned Random Forest")
with m3:
    st.metric("Test ROC-AUC", f"{test_auc:.4f}")
st.caption("Model is trained from the included Telco Customer Churn dataset using the project’s Random Forest settings.")

st.subheader("Enter customer details")
st.write("Choose the customer's service and billing details, then click **Predict churn risk**.")

with st.form("customer_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    with c2:
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        device = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
    with c3:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=500.0, value=85.0, step=1.0)
        total = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=255.0, step=10.0)
    submitted = st.form_submit_button("🔍 Predict churn risk", use_container_width=True, type="primary")

if submitted:
    customer = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": device, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total
    }])
    encoded = pd.get_dummies(customer, drop_first=True).reindex(columns=feature_columns, fill_value=0).astype(int)
    probability = float(model.predict_proba(encoded)[0][1] * 100)
    churn_prediction = int(model.predict(encoded)[0])
    st.markdown("### Prediction result")
    st.progress(min(max(probability / 100, 0.0), 1.0))
    left, right = st.columns([1, 2])
    with left:
        st.metric("Estimated churn probability", f"{probability:.1f}%")
    with right:
        if probability >= 50:
            st.error("HIGH CHURN RISK — this customer may be more likely to leave.")
            st.markdown("**Suggested retention actions**\n- Reach out to understand concerns\n- Review plan value and service experience\n- Consider an appropriate loyalty offer")
        else:
            st.success("LOW CHURN RISK — this customer is currently predicted as less likely to leave.")
            st.markdown("**Suggested action**\n- Continue good service and consider loyalty benefits")
    st.caption("This is a model estimate, not a guarantee. Use it as decision support and verify customer circumstances before taking action.")

with st.expander("About this project"):
    st.write("This educational project uses customer account, service and billing attributes to estimate churn risk. The model was developed with Python, pandas and scikit-learn; SHAP was used in the project notebook to interpret feature influence.")
st.markdown('<p class="small-note">Student ML project • Customer churn risk is an estimate, not a certainty.</p>', unsafe_allow_html=True)
