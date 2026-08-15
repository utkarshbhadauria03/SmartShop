import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


st.set_page_config(
    page_title="Shop Smart Revenue Predictor",
    page_icon="🛒",
    layout="wide"
)

# The notebook uses these columns.
CATEGORICAL_COLS = ["Month", "VisitorType"]

NUMERICAL_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Weekend",
]


@st.cache_data
def load_data():
    # Supports both the notebook filename and the uploaded filename.
    possible_files = [
        "shop_smart_ecommerce.csv",
        "shop_smart_ecommerce(1).csv",
    ]

    for file in possible_files:
        try:
            return pd.read_csv(file)
        except FileNotFoundError:
            continue

    raise FileNotFoundError(
        "Dataset not found. Upload shop_smart_ecommerce.csv "
        "to the same GitHub repository as app.py."
    )


@st.cache_resource
def train_model():
    df = load_data()

    X = df.drop("Revenue", axis=1)
    y = df["Revenue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLS
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_COLS
            )
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Final model exactly follows the notebook:
    # max_depth=5, min_samples_split=20, min_samples_leaf=50
    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=50,
        random_state=42
    )

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return model, preprocessor, metrics, importance_df


# ---------------------------------------------------------
# App
# ---------------------------------------------------------
st.title("🛒 Shop Smart — Revenue Prediction")
st.markdown(
    "Predict whether an e-commerce browsing session is likely to "
    "**generate revenue (purchase)** using the final pruned "
    "Decision Tree from the project notebook."
)

try:
    df = load_data()
    model, preprocessor, metrics, importance_df = train_model()
except Exception as e:
    st.error(str(e))
    st.stop()


# ---------------------------------------------------------
# Sidebar model information
# ---------------------------------------------------------
with st.sidebar:
    st.header("🤖 Model")
    st.write("**Algorithm:** Decision Tree Classifier")
    st.write("**Max Depth:** 5")
    st.write("**Min Samples Split:** 20")
    st.write("**Min Samples Leaf:** 50")

    st.divider()
    st.subheader("Test Metrics")

    st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    st.metric("Precision", f"{metrics['precision']:.2%}")
    st.metric("Recall", f"{metrics['recall']:.2%}")
    st.metric("F1 Score", f"{metrics['f1']:.4f}")


# ---------------------------------------------------------
# Prediction form
# ---------------------------------------------------------
st.subheader("📊 Session Information")

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        administrative = st.number_input(
            "Administrative Pages",
            min_value=0,
            value=int(df["Administrative"].median()),
            step=1
        )

        administrative_duration = st.number_input(
            "Administrative Duration",
            min_value=0.0,
            value=float(df["Administrative_Duration"].median()),
            step=1.0
        )

        informational = st.number_input(
            "Informational Pages",
            min_value=0,
            value=int(df["Informational"].median()),
            step=1
        )

        informational_duration = st.number_input(
            "Informational Duration",
            min_value=0.0,
            value=float(df["Informational_Duration"].median()),
            step=1.0
        )

        product_related = st.number_input(
            "Product Related Pages",
            min_value=0,
            value=int(df["ProductRelated"].median()),
            step=1
        )

    with col2:
        product_related_duration = st.number_input(
            "Product Related Duration",
            min_value=0.0,
            value=float(df["ProductRelated_Duration"].median()),
            step=1.0
        )

        bounce_rates = st.number_input(
            "Bounce Rate",
            min_value=0.0,
            max_value=1.0,
            value=float(df["BounceRates"].median()),
            step=0.01,
            format="%.4f"
        )

        exit_rates = st.number_input(
            "Exit Rate",
            min_value=0.0,
            max_value=1.0,
            value=float(df["ExitRates"].median()),
            step=0.01,
            format="%.4f"
        )

        page_values = st.number_input(
            "Page Value",
            min_value=0.0,
            value=float(df["PageValues"].median()),
            step=0.1,
            format="%.4f"
        )

        special_day = st.number_input(
            "Special Day",
            min_value=0.0,
            max_value=1.0,
            value=float(df["SpecialDay"].median()),
            step=0.05
        )

    with col3:
        operating_systems = st.number_input(
            "Operating System",
            min_value=1,
            value=int(df["OperatingSystems"].median()),
            step=1
        )

        browser = st.number_input(
            "Browser",
            min_value=1,
            value=int(df["Browser"].median()),
            step=1
        )

        region = st.number_input(
            "Region",
            min_value=1,
            value=int(df["Region"].median()),
            step=1
        )

        traffic_type = st.number_input(
            "Traffic Type",
            min_value=1,
            value=int(df["TrafficType"].median()),
            step=1
        )

    st.subheader("👤 Visitor Information")

    col4, col5, col6 = st.columns(3)

    with col4:
        month_options = sorted(df["Month"].dropna().unique().tolist())
        month = st.selectbox("Month", month_options)

    with col5:
        visitor_options = sorted(df["VisitorType"].dropna().unique().tolist())
        visitor_type = st.selectbox("Visitor Type", visitor_options)

    with col6:
        weekend = st.selectbox(
            "Weekend Visit?",
            [False, True],
            format_func=lambda x: "Yes" if x else "No"
        )

    submitted = st.form_submit_button(
        "🔮 Predict Revenue",
        use_container_width=True
    )


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if submitted:

    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_systems,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": weekend,
    }])

    processed_input = preprocessor.transform(input_data)

    prediction = model.predict(processed_input)[0]
    probabilities = model.predict_proba(processed_input)[0]

    # Revenue is boolean in the dataset:
    # True = purchase/revenue, False = no purchase.
    revenue_probability = float(probabilities[1])

    st.divider()
    st.subheader("🎯 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if bool(prediction):
            st.success("### 🟢 Purchase Likely")
            st.write("The model predicts that this session is likely to generate revenue.")
        else:
            st.warning("### 🔴 No Purchase Likely")
            st.write("The model predicts that this session is unlikely to generate revenue.")

    with result_col2:
        st.metric(
            "Purchase Probability",
            f"{revenue_probability:.2%}"
        )

    st.progress(revenue_probability)


# ---------------------------------------------------------
# Feature importance
# ---------------------------------------------------------
st.divider()
st.subheader("⭐ Top Feature Importances")

top_features = importance_df.head(10).copy()
top_features = top_features.set_index("Feature")

st.bar_chart(top_features["Importance"])

st.caption(
    "Feature importance is calculated from the final pruned Decision Tree "
    "used in the project notebook."
)

# Dataset information
with st.expander("📁 Dataset Information"):
    st.write(f"Rows: **{df.shape[0]:,}**")
    st.write(f"Columns: **{df.shape[1]:,}**")
    st.dataframe(df.head(10), use_container_width=True)
