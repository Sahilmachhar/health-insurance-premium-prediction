# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import os

# Load your dataset
# df = pd.read_csv(r"C:\Users\sahil\Desktop\Research\project\Health_insurance.csv")
df = pd.read_csv("data/Health_insurance.csv")

# Display basic information
print("Dataset Shape:", df.shape)
print("\nDataset Info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values if any
df = df.dropna()

# Encode categorical variables
label_encoders = {}
categorical_columns = df.select_dtypes(include=["object"]).columns

for col in categorical_columns:
    if col != "charges":  # Assuming 'charges' is your target variable
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Separate features and target
# Adjust 'charges' to your actual target column name
X = df.drop("charges", axis=1)  # Replace 'charges' with your target column
y = df["charges"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train basic Random Forest model
print("\n=== Training Basic Random Forest Model ===")
rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

# Evaluate basic model
print(f"Training R² Score: {r2_score(y_train, y_pred_train):.4f}")
print(f"Testing R² Score: {r2_score(y_test, y_pred_test):.4f}")
print(f"Testing RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.2f}")
print(f"Testing MAE: {mean_absolute_error(y_test, y_pred_test):.2f}")

# Cross-validation
cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring="r2")
print(f"Cross-Validation R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Hyperparameter tuning
print("\n=== Hyperparameter Tuning ===")
param_grid = {
    "n_estimators": [100, 150, 200],
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    verbose=2,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV R² Score: {grid_search.best_score_:.4f}")

# Train final model with best parameters
best_rf_model = grid_search.best_estimator_
y_pred_train_best = best_rf_model.predict(X_train)
y_pred_test_best = best_rf_model.predict(X_test)

print("\n=== Best Model Performance ===")
print(f"Training R² Score: {r2_score(y_train, y_pred_train_best):.4f}")
print(f"Testing R² Score: {r2_score(y_test, y_pred_test_best):.4f}")
print(f"Testing RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test_best)):.2f}")
print(f"Testing MAE: {mean_absolute_error(y_test, y_pred_test_best):.2f}")

# Feature importance
feature_importance = pd.DataFrame(
    {"feature": X.columns, "importance": best_rf_model.feature_importances_}
).sort_values("importance", ascending=False)

print("\n=== Feature Importance ===")
print(feature_importance)

# Save the model and encoders
# joblib.dump(best_rf_model, "insurance_model.pkl")
# joblib.dump(label_encoders, "label_encoders.pkl")
# joblib.dump(X.columns.tolist(), "feature_names.pkl")
os.makedirs("models", exist_ok=True)

joblib.dump(best_rf_model, "models/insurance_model.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")
joblib.dump(X.columns.tolist(), "models/feature_names.pkl")

print("\nModel saved as 'insurance_model.pkl'")
print("Label encoders saved as 'label_encoders.pkl'")
print("Feature names saved as 'feature_names.pkl'")
