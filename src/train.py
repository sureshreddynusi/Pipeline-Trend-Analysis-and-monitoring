import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

# ------------------------------
# 1. LOAD DATASET
# ------------------------------
df = pd.read_csv("data/gcp_pipeline_full_feature_dataset.csv", parse_dates=["timestamp"])

# Convert label
df["label_fail"] = (df["pipeline_status"] == "FAILED").astype(int)

# Features used
features = [
    "data_volume_mb","processing_time_sec","error_count","retry_count",
    "cpu_usage_percent","memory_usage_percent","backlog_messages",
    "schema_error_flag","external_error_flag","last_3_day_avg_volume",
    "last_7_day_error_rate","day_of_week"
]

df = df.dropna(subset=features + ["label_fail"])
X = df[features]
y = df["label_fail"]

# ------------------------------
# 2. TRAIN/TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 3. TRAIN MODEL
# ------------------------------
clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)
clf.fit(X_train, y_train)

# ------------------------------
# 4. EVALUATION
# ------------------------------
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nROC AUC:", roc_auc_score(y_test, y_proba))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# Feature importances
importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature Importances:\n")
print(importances)

# ------------------------------
# 5. SAVE MODEL
# ------------------------------
joblib.dump(clf, "models/failure_model.pkl")
print("\nModel saved as: failure_model.pkl")
