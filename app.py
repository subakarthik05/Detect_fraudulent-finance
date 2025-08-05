import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.title("🧾 Invoice Fraud Detection App")

# Load dataset
df = pd.read_csv("invoice_data.csv")

# Preprocessing
df["invoice_date"] = pd.to_datetime(df["invoice_date"])
df["day_of_week"] = df["invoice_date"].dt.dayofweek

features = ["vendor_id", "invoice_amount", "payment_days", "department", "day_of_week"]
X = df[features]
y = df["is_fraud"]

# Encode categorical features
X_encoded = X.copy()
label_encoders = {}
for col in ["vendor_id", "department"]:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Train model
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

st.markdown("### 📤 Upload new invoice data (CSV)")
uploaded_file = st.file_uploader("Upload File", type=["csv"])

if uploaded_file is not None:
    new_data = pd.read_csv(uploaded_file)
    new_data["invoice_date"] = pd.to_datetime(new_data["invoice_date"])
    new_data["day_of_week"] = new_data["invoice_date"].dt.dayofweek

    X_new = new_data[features]
    for col in ["vendor_id", "department"]:
        X_new[col] = label_encoders[col].transform(X_new[col])

    predictions = model.predict(X_new)
    probabilities = model.predict_proba(X_new)[:, 1]

    new_data["fraud_prediction"] = predictions
    new_data["fraud_probability"] = probabilities.round(2)

    st.markdown("### 🧪 Prediction Results")
    st.write(new_data[["invoice_id", "vendor_id", "invoice_amount", "fraud_prediction", "fraud_probability"]])

    suspicious = new_data[new_data["fraud_prediction"] == 1]
    if not suspicious.empty:
        st.error(f"⚠️ {len(suspicious)} suspicious invoices detected!")
    else:
        st.success("✅ No suspicious invoices detected.")