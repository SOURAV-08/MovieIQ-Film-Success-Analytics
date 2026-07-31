import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Load data
df = pd.read_csv("movies.csv")
df['success'] = (df['revenue'] > df['budget']).astype(int)

# 1. Feature Selection
# Exclude 'title' (non-predictive text) and 'revenue' (prevents target leakage)
X = df[['budget', 'popularity', 'runtime', 'vote_average']]
y = df['success']

# 2. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# 4. Evaluation
y_pred = rf_model.predict(X_test)

print("--- STAGE 4 MODEL EVALUATION RESULTS ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.2%}")
print(f"Precision: {precision_score(y_test, y_pred):.2%}")
print(f"Recall:    {recall_score(y_test, y_pred):.2%}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFeature Importances:")
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
for feat, score in importances.items():
    print(f"  - {feat}: {score:.4f}")