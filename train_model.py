import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


# 1. Load dataset
DATA_PATH = "dataset/ai4i2020.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 2. Select and rename features
feature_mapping = {
    "Air temperature [K]": "Air temperature K",
    "Process temperature [K]": "Process temperature K",
    "Rotational speed [rpm]": "Rotational speed rpm",
    "Torque [Nm]": "Torque Nm",
    "Tool wear [min]": "Tool wear min"
}

features = list(feature_mapping.keys())

X = df[features].rename(columns=feature_mapping)
y = df["Machine failure"]


# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 4. Create machine learning models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss"
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])
}


# 5. Create models folder
os.makedirs("models", exist_ok=True)


# 6. Train and evaluate models
results = []

for name, model in models.items():

    print("\nTraining", name, "...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    # Store evaluation results
    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2)
    })

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        os.path.join("models", filename)
    )

    print(name, "model saved successfully!")


# 7. Save model performance results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_performance.csv",
    index=False
)

print("\n========== MODEL PERFORMANCE ==========")
print(results_df.to_string(index=False))

print("\nAll three models trained and saved successfully!")
print("Performance results saved in model_performance.csv")