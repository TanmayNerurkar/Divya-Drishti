import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import shap

# Load Excel
file_path = r"D:\Desktop\drishti\crowd_flow_india_2_years_new.xlsx"
df = pd.read_excel(file_path)

# Process date
date_col = [c for c in df.columns if 'date' in c.lower()][0]
df['date'] = pd.to_datetime(df[date_col], errors='coerce')

# Feature engineering
df['day_of_week'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['week_of_year'] = df['date'].dt.isocalendar().week

df.drop(columns=[date_col, 'date'], inplace=True, errors='ignore')

# Encode categorical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
df.fillna(0, inplace=True)

target_col = "Crowd_Count (in Thousands)"
df["Crowd_Label"] = (df[target_col] > df[target_col].median()).astype(int)

X = df.drop(columns=[target_col, "Crowd_Label"])
y = df["Crowd_Label"]

# Train model
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X, y)

# Save model and columns
joblib.dump(clf, "crowd_model.pkl")
joblib.dump(list(X.columns), "crowd_model_columns.pkl")

# Optional: SHAP explainer
explainer = shap.TreeExplainer(clf)
joblib.dump(explainer, "crowd_model_explainer.pkl")

print("Model training complete and saved!")
