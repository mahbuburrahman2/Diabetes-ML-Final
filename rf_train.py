import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("diabetes.csv")
print(df.head())
print("Shape:", df.shape)

# 2. Preprocessing
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 3. Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Hyperparameter tuning
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10]
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy")
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best Params:", grid.best_params_)

# 6. Cross-validation
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
print("CV Mean:", cv_scores.mean())
print("CV Std:", cv_scores.std())

# 7. Evaluation
y_pred = best_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 8. Save model
with open("diabetes_rf_pipeline.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Model saved successfully!")
