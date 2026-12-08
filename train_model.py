import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


# ==================================
# 1. PROJECT PATHS
# ==================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "ai4i2020.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# ==================================
# 2. LOAD DATASET
# ==================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==================================
# 3. CLEAN COLUMN NAMES
# ==================================

df.columns = (
    df.columns.astype(str)
    .str.replace(r'[\[\]<]', '', regex=True)
    .str.strip()
)

print("\nColumn names cleaned successfully!")


# ==================================
# 4. SELECT FEATURES AND TARGET
# ==================================

features = [
    "Air temperature K",
    "Process temperature K",
    "Rotational speed rpm",
    "Torque Nm",
    "Tool wear min"
]

X = df[features].copy()

y = df["Machine failure"]


# ==================================
# 5. SPLIT DATASET
# ==================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Dataset split successfully!")


# ==================================
# 6. DEFINE MODELS
# ==================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=2
    ),

    "XGBoost": XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=2,
        tree_method="hist"
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced"
        ))
    ])

}


# ==================================
# 7. TRAIN AND EVALUATE MODELS
# ==================================

for name, model in models.items():

    print("\n------------------------------")
    print("Training", name, "...")
    print("------------------------------")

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

    print("\nResults for", name)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    # Save trained model

    filename = name.lower().replace(" ", "_") + ".pkl"

    save_path = os.path.join(MODEL_DIR, filename)

    joblib.dump(model, save_path)

    print("\nModel saved:", filename)


# ==================================
# 8. COMPLETION MESSAGE
# ==================================

print("\n================================")
print("ALL THREE MODELS TRAINED!")
print("ALL MODELS SAVED SUCCESSFULLY!")
print("================================")