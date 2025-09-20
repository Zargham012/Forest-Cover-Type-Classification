# ---------------- IMPORT LIBRARIES ----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier

# ---------------- LOAD DATASET ----------------
print("Loading dataset...")

# Local file load karo
data = pd.read_csv("covtype.data.gz", header=None)

print("First 5 rows:\n", data.head())
print("\nShape:", data.shape)

# Target column last hota hai (Cover_Type)
print("\nTarget classes:", np.unique(data.iloc[:, -1]))

columns = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
] + \
[ f"Wilderness_Area_{i}" for i in range(4) ] + \
[ f"Soil_Type_{i}" for i in range(40) ] + ["Cover_Type"]

data.columns = columns

print(data.head())
print("\nColumns:", data.columns)

# ---------------- FEATURES & TARGET ----------------
X = data.drop("Cover_Type", axis=1)
y = data["Cover_Type"]

# Encode target labels (1–7 → 0–6 for XGBoost)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Optional: scale quantitative features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- TRAIN-TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---------------- RANDOM FOREST ----------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Decode back to original labels for report
print("\nRandom Forest Report:\n", classification_report(le.inverse_transform(y_test),
                                                        le.inverse_transform(y_pred_rf)))

# -------------- Confusion Matrix ---------------
cm_rf = confusion_matrix(le.inverse_transform(y_test),
                         le.inverse_transform(y_pred_rf))
plt.figure(figsize=(8,6))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------- Feature Importance --------------
importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False)[:15]

ax = top_features.plot(
    kind="bar", 
    figsize=(12,6), 
    title="Top 15 Important Features (RF)"
)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()                   
plt.show()

# ---------------- XGBOOST ----------------
print("\nTraining XGBoost...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

print("\nXGBoost Report:\n", classification_report(le.inverse_transform(y_test),
                                                  le.inverse_transform(y_pred_xgb)))

# --------------- Confusion Matrix -------------
cm_xgb = confusion_matrix(le.inverse_transform(y_test),
                          le.inverse_transform(y_pred_xgb))
plt.figure(figsize=(8,6))
sns.heatmap(cm_xgb, annot=True, fmt="d", cmap="Greens")
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------- COMPARISON ----------------
acc_rf = accuracy_score(y_test, y_pred_rf)
acc_xgb = accuracy_score(y_test, y_pred_xgb)

print("\nModel Comparison:")
print("Random Forest Accuracy:", acc_rf)
print("XGBoost Accuracy:", acc_xgb)

# ---------------- BONUS: SIMPLE HYPERPARAM TUNING ----------------
print("\nRunning Hyperparameter Tuning for Random Forest (this may take time)...")
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20, None]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid,
                    cv=3, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("\nBest Parameters (RF):", grid.best_params_)
print("Best Accuracy (RF):", grid.best_score_)

# ---------------- Comparison Table -------------
results = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost"],
    "Accuracy": [acc_rf, acc_xgb]
})
print(results)
