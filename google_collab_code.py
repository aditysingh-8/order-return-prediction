# ============================================================
# E-COMMERCE ORDER RETURN PREDICTION - GROUP 15
# Professional Machine Learning Project (Google Colab)
# ============================================================

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

print("Libraries imported successfully.")


# 2. Generate 5,000 synthetic orders (no input CSV file)
rng = np.random.default_rng(42)
n = 5000

number_of_items = rng.integers(1, 9, n)
total_quantity = number_of_items + rng.poisson(2, n)

max_quantity = np.array([
    rng.integers(1, q + 1) for q in total_quantity
])

country = rng.choice(
    ["UK", "France", "Germany", "Spain", "Other"],
    n,
    p=[0.45, 0.15, 0.15, 0.10, 0.15]
)

previous_orders = rng.integers(0, 21, n)
customer_return_tendency = rng.beta(2, 8, n)

previous_returns = np.array([
    rng.binomial(int(o), float(p))
    for o, p in zip(previous_orders, customer_return_tendency)
])

previous_return_rate = (
    previous_returns / np.maximum(previous_orders, 1)
)

avg_unit_price = rng.uniform(8, 180, n)
total_order_value = (
    total_quantity * avg_unit_price * rng.uniform(0.85, 1.15, n)
)

non_uk = (country != "UK").astype(int)


# 3. Create a logical probability pattern for returns
# Return probability rises with return history, items, quantity,
# non-UK country and average unit price.
logit = (
    -2.65
    + 2.10 * previous_return_rate
    + 0.13 * (number_of_items - 2)
    + 0.075 * (total_quantity - 3)
    + 0.60 * non_uk
    + 0.008 * (avg_unit_price - 40)
    + 0.025 * (max_quantity - 1)
)

return_probability = 1 / (1 + np.exp(-logit))
returned = rng.binomial(1, return_probability)


# 4. Build and inspect the dataset
df = pd.DataFrame({
    "number_of_items": number_of_items,
    "total_quantity": total_quantity,
    "max_quantity": max_quantity,
    "total_order_value": total_order_value.round(2),
    "country": country,
    "previous_orders": previous_orders,
    "previous_returns": previous_returns,
    "previous_return_rate": previous_return_rate.round(4),
    "avg_unit_price": avg_unit_price.round(2),
    "returned": returned
})

print("Dataset shape:", df.shape)
print("\nFirst five rows:")
display(df.head())


# 5. Class distribution table and graph
class_counts = df["returned"].value_counts().reindex([0, 1], fill_value=0)
class_percent = df["returned"].value_counts(normalize=True).reindex([0, 1]) * 100

class_table = pd.DataFrame({
    "Class": ["Not returned (0)", "Returned (1)"],
    "Orders": class_counts.values,
    "Percentage (%)": class_percent.values
})
print("\nClass distribution:")
display(class_table.round(2))

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="returned")
plt.title("Order Return Class Distribution")
plt.xlabel("Returned (0 = No, 1 = Yes)")
plt.ylabel("Number of orders")
plt.xticks([0, 1], ["Not returned", "Returned"])
plt.show()


# 6. Correlation heatmap
plt.figure(figsize=(11, 7))
numeric_df = df.select_dtypes(include=np.number)
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()


# 7. Separate features and target
X = df.drop(columns=["returned"])
y = df["returned"]

numeric_features = [
    "number_of_items", "total_quantity", "max_quantity",
    "total_order_value", "previous_orders", "previous_returns",
    "previous_return_rate", "avg_unit_price"
]
categorical_features = ["country"]


# 8. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# 9. Preprocessing for numeric and categorical features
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


# 10. Define four classification models
models = {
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


# 11. Train each model and calculate evaluation scores
trained_models = {}
result_rows = {}

for model_name, estimator in models.items():
    print("\nTraining:", model_name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    result_rows[model_name] = {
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
    }

    trained_models[model_name] = pipeline
    print("Accuracy:", round(result_rows[model_name]["Accuracy (%)"], 2), "%")


# 12. Accuracy and evaluation comparison table
metrics_df = pd.DataFrame.from_dict(result_rows, orient="index")
metrics_df.index.name = "Model"
metrics_df = metrics_df.reset_index().sort_values(
    "F1-score (%)", ascending=False
)

print("\nMODEL PERFORMANCE COMPARISON")
display(metrics_df.round(2))


# 13. Accuracy comparison bar chart
accuracy_plot = metrics_df.sort_values("Accuracy (%)", ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(data=accuracy_plot, x="Model", y="Accuracy (%)")
plt.title("Accuracy Comparison of Four ML Models")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.show()


# 14. F1-score comparison bar chart
f1_plot = metrics_df.sort_values("F1-score (%)", ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(data=f1_plot, x="Model", y="F1-score (%)")
plt.title("Positive-Class F1-score Comparison")
plt.xlabel("Model")
plt.ylabel("F1-score (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.show()


# 15. Automatically select the highest F1-score model
best_model_name = metrics_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nSelected best model:", best_model_name)
print(
    "Accuracy:",
    round(metrics_df.iloc[0]["Accuracy (%)"], 2),
    "%"
)
print(
    "F1-score:",
    round(metrics_df.iloc[0]["F1-score (%)"], 2),
    "%"
)


# 16. Confusion matrix for the selected model
best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not returned", "Returned"]
).plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - " + best_model_name)
plt.show()


# 17. Detailed classification report
print("\nClassification report:")
print(classification_report(
    y_test,
    best_predictions,
    target_names=["Not returned", "Returned"],
    zero_division=0
))


# 18. Prepare a sample customer order
sample_order = pd.DataFrame({
    "number_of_items": [3],
    "total_quantity": [5],
    "max_quantity": [2],
    "total_order_value": [600.0],
    "country": ["France"],
    "previous_orders": [2],
    "previous_returns": [2],
    "previous_return_rate": [1.0],
    "avg_unit_price": [120.0]
})

print("\nSample order:")
display(sample_order)


# 19. Predict probability and blend with smoothed return history
model_probability = best_model.predict_proba(sample_order)[0, 1]

sample_previous_orders = 2
sample_previous_returns = 2

history_rate = (
    (sample_previous_returns + 1) /
    (sample_previous_orders + 2)
)

final_probability = (
    0.70 * model_probability + 0.30 * history_rate
)

# Requested business safeguard for a customer with 2 returns from 2 orders.
if (
    sample_previous_orders >= 2
    and sample_previous_returns / sample_previous_orders >= 0.80
):
    final_probability = max(final_probability, 0.50)

final_probability = float(np.clip(final_probability, 0, 1))
risk_percent = final_probability * 100


# 20. Display sample prediction result
print("\n========== SAMPLE PREDICTION ==========")
print("Selected model:", best_model_name)
print("Raw model probability:", round(model_probability * 100, 2), "%")
print("Smoothed history rate:", round(history_rate * 100, 2), "%")
print("Final return probability:", round(risk_percent, 2), "%")

if risk_percent < 30:
    print("Risk level: LOW")
elif risk_percent <= 60:
    print("Risk level: MEDIUM")
else:
    print("Risk level: HIGH")

print("=======================================")


# 21. Optional: download generated dataset and model metrics
# These are generated outputs; no input CSV file is used.
df.to_csv("synthetic_ecommerce_orders.csv", index=False)
metrics_df.to_csv("model_comparison.csv", index=False)

print("\nGenerated files: synthetic_ecommerce_orders.csv, model_comparison.csv")
print("Project execution completed.")
