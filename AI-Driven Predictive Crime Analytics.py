# =========================================
# AI-DRIVEN PREDICTIVE CRIME ANALYTICS
# FINAL WORKING VERSION (YOUR DATASET)
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. LOAD DATASET
file_path = "crime_dataset_india.csv"
df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

print("Dataset Loaded Successfully")
print(df.head())
print(df.info())

# 2. HANDLE MISSING VALUES
df['Weapon Used'] = df['Weapon Used'].fillna("Unknown")

df['Victim Age'] = pd.to_numeric(df['Victim Age'], errors='coerce')
df['Victim Age'] = df['Victim Age'].fillna(df['Victim Age'].median())

# 3. DROP IRRELEVANT COLUMNS
df.drop([
    'Report Number',
    'Date Reported',
    'Date of Occurrence',
    'Time of Occurrence',
    'Date Case Closed'
], axis=1, inplace=True)

# 4. EXPLORATORY DATA ANALYSIS
plt.figure(figsize=(8,5))
sns.countplot(
    y=df['Crime Description'],
    order=df['Crime Description'].value_counts().index
)
plt.title("Crime Description Distribution")
plt.show()

# 5. LABEL ENCODING
label_encoders = {}
categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("Categorical Encoding Completed")

# 6. FEATURES & TARGET
TARGET = 'Crime Description'
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# 7. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. FEATURE SCALING
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 9. MODEL TRAINING
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    random_state=42
)
model.fit(X_train, y_train)

# 10. PREDICTION
y_pred = model.predict(X_test)

# 11. EVALUATION
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# 12. FEATURE IMPORTANCE
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:\n", feature_importance)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title("Feature Importance")
plt.show()

# 13. SAMPLE PREDICTION
sample = X.iloc[0:1]
sample_scaled = scaler.transform(sample)
pred = model.predict(sample_scaled)

predicted_crime = label_encoders['Crime Description'].inverse_transform(pred)
print("\nPredicted Crime Type:", predicted_crime[0])

print("\nAI-Driven Predictive Crime Analytics Completed Successfully!")
