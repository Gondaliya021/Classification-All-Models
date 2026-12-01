import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODEL_PATH = "best_cut_classifier.joblib"
SCALER_PATH = "clf_scaler.joblib"
CAT_ENCODER_PATH = "clf_cat_encoder.joblib"
TARGET_ENCODER_PATH = "clf_target_encoder.joblib"


@st.cache_resource
def train_and_evaluate_from_bytes(csv_bytes: bytes):
  import io

  df = pd.read_csv(io.BytesIO(csv_bytes))
  if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

  target_col = "cut"
  if target_col not in df.columns:
    raise ValueError(
        f"Target column '{target_col}' not found in uploaded CSV."
    )

  x = df.drop(columns=[target_col])
  y_raw = df[target_col]

  target_encoder = LabelEncoder()
  y = target_encoder.fit_transform(y_raw)

  x_train, x_test, y_train, y_test = train_test_split(
      x, y, test_size=0.2, random_state=42, stratify=y
  )

  cat_cols = [c for c in ["color", "clarity"] if c in x_train.columns]
  num_cols = [c for c in x_train.columns if c not in cat_cols]

  scaler = StandardScaler()
  num_train_s = pd.DataFrame(
      scaler.fit_transform(x_train[num_cols]),
      columns=num_cols,
      index=x_train.index,
  )
  num_test_s = pd.DataFrame(
      scaler.transform(x_test[num_cols]),
      columns=num_cols,
      index=x_test.index,
  )

  categories = []
  if "color" in cat_cols:
    categories.append(["J", "I", "H", "G", "F", "E", "D"])
  if "clarity" in cat_cols:
    categories.append(["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])

  cat_encoder = OrdinalEncoder(categories=categories)
  cat_train_e = pd.DataFrame(
      cat_encoder.fit_transform(x_train[cat_cols]),
      columns=cat_cols,
      index=x_train.index,
  )
  cat_test_e = pd.DataFrame(
      cat_encoder.transform(x_test[cat_cols]),
      columns=cat_cols,
      index=x_test.index,
  )

  x_train_new = pd.concat([num_train_s, cat_train_e], axis=1)
  x_test_new = pd.concat([num_test_s, cat_test_e], axis=1)

  models = {
      "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
      "Decision Tree": DecisionTreeClassifier(random_state=42),
      "Random Forest": RandomForestClassifier(
          n_estimators=100, random_state=42, n_jobs=-1
      ),
      "Gradient Boosting": GradientBoostingClassifier(random_state=42),
      "AdaBoost": AdaBoostClassifier(random_state=42),
      "KNN Classifier": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
      "Gaussian Naive Bayes": GaussianNB(),
      "XGBoost Classifier": XGBClassifier(
          random_state=42, n_jobs=-1, eval_metric="mlogloss"
      ),
  }

  rows = []
  fitted_models = {}

  for name, clf in models.items():
    clf.fit(x_train_new, y_train)
    fitted_models[name] = clf

    train_preds = clf.predict(x_train_new)
    test_preds = clf.predict(x_test_new)

    rows.append({
        "Model": name,
        "Train_Acc": round(float(accuracy_score(y_train, train_preds)), 4),
        "Test_Acc": round(float(accuracy_score(y_test, test_preds)), 4),
        "Train_F1": round(
            float(f1_score(y_train, train_preds, average="weighted")), 4
        ),
        "Test_F1": round(
            float(f1_score(y_test, test_preds, average="weighted")), 4
        ),
    })

  results_df = pd.DataFrame(rows).sort_values(by="Test_F1", ascending=False)
  best_model_name = results_df.iloc[0]["Model"]
  best_model = fitted_models[best_model_name]

  best_test_preds = best_model.predict(x_test_new)
  report_text = classification_report(
      y_test, best_test_preds, target_names=target_encoder.classes_
  )

  joblib.dump(best_model, MODEL_PATH)
  joblib.dump(scaler, SCALER_PATH)
  joblib.dump(cat_encoder, CAT_ENCODER_PATH)
  joblib.dump(target_encoder, TARGET_ENCODER_PATH)

  return (
      best_model,
      scaler,
      cat_encoder,
      target_encoder,
      best_model_name,
      results_df,
      report_text,
      num_cols,
      cat_cols,
  )


# --- STREAMLIT UI ---
st.set_page_config(
    page_title="Diamond Cut Classifier", page_icon="💎", layout="centered"
)
st.title("💎 Diamond Cut Classifier")
st.write(
    "Step 1: Upload your CSV file. Step 2: Click **Train & Evaluate Models**."
)

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
  st.info("Please upload a CSV file to enable model training and prediction.")
  st.stop()

st.success(f"Uploaded: **{uploaded_file.name}**")

if st.button(
    "Train & Evaluate Models", type="primary", use_container_width=True
):
  with st.spinner("Training and evaluating all classification models..."):
    try:
      artifacts = train_and_evaluate_from_bytes(uploaded_file.getvalue())
      st.session_state["clf_artifacts"] = artifacts
    except Exception as exc:
      st.error(f"Error during training: {exc}")
      st.stop()

if "clf_artifacts" not in st.session_state:
  st.warning("Click **Train & Evaluate Models** above to run training.")
  st.stop()

(
    model,
    scaler,
    cat_encoder,
    target_encoder,
    best_model_name,
    results_df,
    report_text,
    num_cols,
    cat_cols,
) = st.session_state["clf_artifacts"]

st.success(f"Best Model Selected: **{best_model_name}**")
with st.expander("View Model Evaluation Results"):
  st.dataframe(results_df, use_container_width=True, hide_index=True)
  st.code(report_text, language="text")

st.subheader("Predict Diamond Cut (Best Model)")
col1, col2 = st.columns(2)

with col1:
  carat = st.number_input(
      "Carat", min_value=0.05, max_value=10.0, value=0.70, step=0.01
  )
  depth = st.number_input(
      "Depth (%)", min_value=40.0, max_value=80.0, value=61.5, step=0.1
  )
  table = st.number_input(
      "Table", min_value=40.0, max_value=100.0, value=57.0, step=0.1
  )
  price = st.number_input(
      "Price ($)", min_value=100.0, max_value=50000.0, value=2500.0, step=10.0
  )
  x_dim = st.number_input(
      "Length x (mm)", min_value=0.0, max_value=15.0, value=5.70, step=0.01
  )
  y_dim = st.number_input(
      "Width y (mm)", min_value=0.0, max_value=15.0, value=5.70, step=0.01
  )
  z_dim = st.number_input(
      "Depth z (mm)", min_value=0.0, max_value=15.0, value=3.50, step=0.01
  )

with col2:
  color = st.selectbox(
      "Color", ["J", "I", "H", "G", "F", "E", "D"], index=3
  )
  clarity = st.selectbox(
      "Clarity",
      ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
      index=3,
  )

if st.button("Predict Cut", type="primary", use_container_width=True):
  raw_inputs = {
      "carat": carat,
      "depth": depth,
      "table": table,
      "price": price,
      "x": x_dim,
      "y": y_dim,
      "z": z_dim,
      "color": color,
      "clarity": clarity,
  }

  num_df = pd.DataFrame(
      [[raw_inputs[c] for c in num_cols]], columns=num_cols
  )
  cat_df = pd.DataFrame(
      [[raw_inputs[c] for c in cat_cols]], columns=cat_cols
  )

  num_scaled = pd.DataFrame(scaler.transform(num_df), columns=num_cols)
  cat_encoded = pd.DataFrame(cat_encoder.transform(cat_df), columns=cat_cols)

  features = pd.concat([num_scaled, cat_encoded], axis=1)
  pred_idx = model.predict(features)[0]
  pred_label = target_encoder.inverse_transform([pred_idx])[0]

  st.success(f"Predicted Diamond Cut: **{pred_label}**")

  if hasattr(model, "predict_proba"):
    probs = model.predict_proba(features)[0]
    prob_df = pd.DataFrame({
        "Cut": target_encoder.classes_,
        "Probability": [round(float(p), 4) for p in probs],
    }).sort_values(by="Probability", ascending=False)
    st.dataframe(prob_df, use_container_width=True, hide_index=True)