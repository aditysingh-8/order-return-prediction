import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


# =========================================================
# 1. PAGE SETTINGS AND PROFESSIONAL THEME
# =========================================================
st.set_page_config(
    page_title="E-Commerce Return Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: white; border: 1px solid #e7ebf2;
        padding: 16px; border-radius: 12px;
    }
    div[data-testid="stForm"] {
        background: white; padding: 18px; border-radius: 14px;
        border: 1px solid #e7ebf2;
    }
    .hero {
        padding: 22px; border-radius: 16px; color: white;
        background: linear-gradient(110deg, #14213d, #2457a6);
        margin-bottom: 18px;
    }
    .muted {color: #667085; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1 style="margin:0;">📦 E-Commerce Return Intelligence</h1>
  <p style="margin:8px 0 0 0;">Machine Learning dashboard for order return-risk analysis</p>
  <p style="margin:4px 0 0 0; opacity:.8;">Group 15 · Internship Project</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 2. CREATE A SYNTHETIC DATASET - NO INPUT CSV REQUIRED
# =========================================================
@st.cache_data
def generate_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)

    # Order size and product quantities
    items = rng.integers(1, 9, n)
    quantity = items + rng.poisson(2, n)
    max_quantity = np.array([rng.integers(1, q + 1) for q in quantity])

    # Country distribution
    countries = rng.choice(
        ["UK", "France", "Germany", "Spain", "Other"],
        n,
        p=[0.45, 0.15, 0.15, 0.10, 0.15]
    )

    # Customer history
    previous_orders = rng.integers(0, 21, n)
    customer_return_tendency = rng.beta(2, 8, n)
    previous_returns = np.array([
        rng.binomial(int(o), float(p))
        for o, p in zip(previous_orders, customer_return_tendency)
    ])
    previous_return_rate = (
        previous_returns / np.maximum(previous_orders, 1)
    )

    # Order value and average price per unit
    avg_unit_price = rng.uniform(8, 180, n)
    order_value = (
        quantity * avg_unit_price * rng.uniform(0.85, 1.15, n)
    )

    non_uk = (countries != "UK").astype(int)

    # Higher return history, larger orders, non-UK location
    # and higher average item price increase return probability.
    logit = (
        -2.65
        + 2.10 * previous_return_rate
        + 0.13 * (items - 2)
        + 0.075 * (quantity - 3)
        + 0.60 * non_uk
        + 0.008 * (avg_unit_price - 40)
        + 0.025 * (max_quantity - 1)
    )
    probability = 1 / (1 + np.exp(-logit))
    returned = rng.binomial(1, probability)

    return pd.DataFrame({
        "number_of_items": items,
        "total_quantity": quantity,
        "max_quantity": max_quantity,
        "total_order_value": order_value.round(2),
        "country": countries,
        "previous_orders": previous_orders,
        "previous_returns": previous_returns,
        "previous_return_rate": previous_return_rate.round(4),
        "avg_unit_price": avg_unit_price.round(2),
        "returned": returned
    })


# =========================================================
# 3. TRAIN FOUR MODELS AND CALCULATE EVALUATION METRICS
# =========================================================
@st.cache_resource
def train_models():
    data = generate_data()

    feature_columns = [
        "number_of_items", "total_quantity", "max_quantity",
        "total_order_value", "country", "previous_orders",
        "previous_returns", "previous_return_rate", "avg_unit_price"
    ]
    X = data[feature_columns]
    y = data["returned"]

    numeric_features = [
        "number_of_items", "total_quantity", "max_quantity",
        "total_order_value", "previous_orders", "previous_returns",
        "previous_return_rate", "avg_unit_price"
    ]
    categorical_features = ["country"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fill missing numeric values, scale numeric features,
    # and one-hot encode country.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model_definitions = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=8,
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=12, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Naive Bayes": GaussianNB()
    }

    fitted = {}
    rows = []

    for name, estimator in model_definitions.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        fitted[name] = pipeline

        rows.append({
            "Model": name,
            "Accuracy (%)": accuracy_score(y_test, predictions) * 100,
            "Precision (%)": precision_score(
                y_test, predictions, zero_division=0
            ) * 100,
            "Recall (%)": recall_score(
                y_test, predictions, zero_division=0
            ) * 100,
            "F1-score (%)": f1_score(
                y_test, predictions, zero_division=0
            ) * 100
        })

    metrics = pd.DataFrame(rows).sort_values(
        "F1-score (%)", ascending=False
    ).reset_index(drop=True)

    # F1-score is used to select a model because return data may be imbalanced.
    best_name = metrics.loc[0, "Model"]
    best_pipeline = fitted[best_name]
    best_predictions = best_pipeline.predict(X_test)
    best_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    evaluation = {
        "X_test": X_test,
        "y_test": y_test,
        "predictions": best_predictions,
        "probabilities": best_probabilities,
        "confusion_matrix": confusion_matrix(y_test, best_predictions),
        "report": classification_report(
            y_test, best_predictions, output_dict=True, zero_division=0
        )
    }

    return data, fitted, metrics, best_name, best_pipeline, evaluation


with st.spinner("Generating 5,000 sample orders and training four ML models..."):
    df, trained_models, model_metrics, best_model_name, best_model, evaluation = train_models()

# Sidebar summary and model comparison
st.sidebar.title("📊 Model Centre")
st.sidebar.caption("Test-set performance")
st.sidebar.dataframe(
    model_metrics[["Model", "Accuracy (%)", "F1-score (%)"]].round(2),
    use_container_width=True,
    hide_index=True
)
st.sidebar.success(f"Selected model: {best_model_name}")
st.sidebar.caption("Selection criterion: highest positive-class F1-score")


# =========================================================
# 4. NAVIGATION TABS
# =========================================================
tab_dashboard, tab_predict, tab_models, tab_data = st.tabs([
    "🏠 Dashboard",
    "🔍 Predict Return",
    "🧠 Model Performance",
    "🗂️ Dataset Explorer"
])


# =========================================================
# 5. DASHBOARD TAB
# =========================================================
with tab_dashboard:
    st.subheader("Business Overview")
    total_orders = len(df)
    returned_orders = int(df["returned"].sum())
    not_returned_orders = total_orders - returned_orders
    return_rate = returned_orders / total_orders * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{total_orders:,}")
    c2.metric("Returned Orders", f"{returned_orders:,}")
    c3.metric("Not Returned", f"{not_returned_orders:,}")
    c4.metric("Return Rate", f"{return_rate:.1f}%")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Order Return Distribution")
        counts = df["returned"].value_counts().reindex([0, 1], fill_value=0)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Not returned", "Returned"], counts.values)
        ax.set_ylabel("Number of orders")
        ax.set_title("Synthetic order class distribution")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("#### Return Rate by Country")
        country_rates = (
            df.groupby("country")["returned"].mean().mul(100)
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        country_rates.plot(kind="bar", ax=ax)
        ax.set_ylabel("Return rate (%)")
        ax.set_xlabel("Country")
        ax.set_title("Return rate by customer country")
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Order Value Distribution")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.histplot(
        data=df, x="total_order_value", hue="returned",
        bins=35, element="step", stat="count", common_norm=False, ax=ax
    )
    ax.set_title("Order value by return status")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Dashboard figures are calculated from the generated synthetic dataset. "
        "They are demonstration data, not live company transactions."
    )


# =========================================================
# 6. PREDICTION TAB
# =========================================================
with tab_predict:
    st.subheader("Check an Individual Order")
    st.write(
        "Enter the order and customer history. Prediction runs only when "
        "you press the Check Order button."
    )

    with st.form("prediction_form", clear_on_submit=False):
        col_a, col_b = st.columns(2)

        with col_a:
            items = st.number_input(
                "Number of Different Items",
                min_value=1, max_value=100, value=2, step=1
            )
            total_quantity = st.number_input(
                "Total Quantity",
                min_value=1, max_value=500, value=4, step=1
            )
            max_quantity = st.number_input(
                "Maximum Quantity of a Single Item",
                min_value=1, max_value=500, value=2, step=1
            )
            order_value = st.number_input(
                "Total Order Value",
                min_value=0.01, max_value=1_000_000.0,
                value=250.0, step=10.0
            )

        with col_b:
            country = st.selectbox(
                "Customer Country",
                ["UK", "France", "Germany", "Spain", "Other"]
            )
            previous_orders = st.number_input(
                "Previous Orders",
                min_value=0, max_value=1000, value=2, step=1
            )
            previous_returns = st.number_input(
                "Previous Returns",
                min_value=0, max_value=1000, value=0, step=1
            )

        submitted = st.form_submit_button(
            "🔍 Check Order", type="primary", use_container_width=True
        )

    if submitted:
        if max_quantity > total_quantity:
            st.error("Maximum quantity cannot exceed total quantity.")
        elif items > total_quantity:
            st.error("Number of different items cannot exceed total quantity.")
        elif previous_returns > previous_orders:
            st.error("Previous returns cannot exceed previous orders.")
        else:
            previous_return_rate = (
                previous_returns / previous_orders
                if previous_orders > 0 else 0.0
            )
            avg_unit_price = order_value / total_quantity

            input_order = pd.DataFrame([{
                "number_of_items": items,
                "total_quantity": total_quantity,
                "max_quantity": max_quantity,
                "total_order_value": order_value,
                "country": country,
                "previous_orders": previous_orders,
                "previous_returns": previous_returns,
                "previous_return_rate": previous_return_rate,
                "avg_unit_price": avg_unit_price
            }])

            model_probability = float(
                best_model.predict_proba(input_order)[0, 1]
            )

            # Smooth the customer's return history so small histories
            # do not produce an unstable 0% or 100% estimate.
            history_rate = (
                (previous_returns + 1) / (previous_orders + 2)
            )

            # Blend model estimate and customer history.
            final_probability = (
                0.70 * model_probability + 0.30 * history_rate
            )

            # Explicit business safeguard requested for 2 returns in 2 orders.
            if (
                previous_orders >= 2
                and previous_returns / previous_orders >= 0.80
            ):
                final_probability = max(final_probability, 0.50)

            final_probability = float(np.clip(final_probability, 0, 1))
            risk_percent = final_probability * 100

            st.divider()
            st.markdown("### Prediction Result")
            r1, r2, r3 = st.columns(3)
            r1.metric("Return Probability", f"{risk_percent:.1f}%")
            r2.metric("Model Used", best_model_name)
            r3.metric("Customer Return History", f"{previous_return_rate * 100:.1f}%")

            st.progress(final_probability)

            if risk_percent < 30:
                st.success("🟢 LOW RISK — predicted return risk is below 30%.")
                risk_level = "Low"
            elif risk_percent <= 60:
                st.warning("🟡 MEDIUM RISK — predicted return risk is 30% to 60%.")
                risk_level = "Medium"
            else:
                st.error("🔴 HIGH RISK — predicted return risk is above 60%.")
                risk_level = "High"

            st.caption(
                "Final score = 70% model probability + 30% smoothed history rate, "
                "with the stated high-return-history safeguard."
            )

            # Download a one-row prediction report.
            report = input_order.copy()
            report["model_probability_percent"] = round(model_probability * 100, 2)
            report["history_rate_percent"] = round(history_rate * 100, 2)
            report["final_return_probability_percent"] = round(risk_percent, 2)
            report["risk_level"] = risk_level
            report["selected_model"] = best_model_name

            st.download_button(
                "⬇️ Download This Prediction Report (CSV)",
                data=report.to_csv(index=False).encode("utf-8"),
                file_name="order_return_prediction_report.csv",
                mime="text/csv"
            )


# =========================================================
# 7. MODEL PERFORMANCE TAB
# =========================================================
with tab_models:
    st.subheader("Compare Machine Learning Models")
    st.write(
        "All four models use the same train-test split. "
        "The selected model is the one with the highest F1-score."
    )

    display_metrics = model_metrics.copy()
    st.dataframe(
        display_metrics.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_data = model_metrics.sort_values("Accuracy (%)", ascending=False)
    ax.bar(plot_data["Model"], plot_data["Accuracy (%)"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy Comparison")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_data = model_metrics.sort_values("F1-score (%)", ascending=False)
    ax.bar(plot_data["Model"], plot_data["F1-score (%)"])
    ax.set_ylabel("F1-score (%)")
    ax.set_title("Positive-Class F1-score Comparison")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(f"#### Confusion Matrix — {best_model_name}")
    cm = evaluation["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not returned", "Returned"],
        yticklabels=["Not returned", "Returned"],
        ax=ax
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    st.pyplot(fig)
    plt.close(fig)

    report_dict = evaluation["report"]
    report_rows = []
    for label, readable in [("0", "Not returned"), ("1", "Returned")]:
        values = report_dict[label]
        report_rows.append({
            "Class": readable,
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1-score": values["f1-score"],
            "Support": int(values["support"])
        })
    st.markdown("#### Classification Report")
    st.dataframe(
        pd.DataFrame(report_rows).round(3),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Model Comparison (CSV)",
        data=model_metrics.to_csv(index=False).encode("utf-8"),
        file_name="model_comparison.csv",
        mime="text/csv"
    )


# =========================================================
# 8. DATASET EXPLORER TAB
# =========================================================
with tab_data:
    st.subheader("Synthetic Dataset Explorer")
    st.write("Explore the generated order records and download a copy for study.")

    st.markdown("#### First 10 Rows")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    st.markdown("#### Dataset Information")
    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(dtype) for dtype in df.dtypes],
        "Missing Values": [int(v) for v in df.isna().sum().values]
    })
    st.dataframe(info, use_container_width=True, hide_index=True)

    st.markdown("#### Correlation Heatmap")
    numeric_df = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(
        numeric_df.corr(), annot=True, cmap="coolwarm",
        fmt=".2f", ax=ax
    )
    ax.set_title("Feature Correlation Heatmap")
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "⬇️ Download Full Synthetic Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_ecommerce_orders.csv",
        mime="text/csv"
    )

    st.caption(
        "The app creates its dataset in Python memory. It does not require "
        "you to upload or maintain an input CSV file."
    )


# =========================================================
# 9. FOOTER AND PROJECT DISCLAIMER
# =========================================================
st.divider()
st.caption(
    "Group 15 | E-Commerce Order Return Prediction | Machine Learning Internship Project"
)
st.caption(
    "Academic demonstration using synthetic data. Model scores and predictions "
    "are not guarantees of real-world customer behaviour."
)
