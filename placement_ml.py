
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("student_placement_data.csv")
df.columns = df.columns.str.strip().str.replace(" ", "_")

features = [
    "CGPA", "Python_Skill", "Communication",
    "Aptitude", "Projects", "Internship"
]
target = "Placement"

# Check required columns
missing = [c for c in features + [target] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=[target]).copy()

numeric = ["CGPA", "Python_Skill", "Communication",
           "Aptitude", "Projects"]
categorical = ["Internship"]

for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[target] = df[target].astype(str).str.strip().str.title()
df["Internship"] = df["Internship"].fillna("No").astype(str).str.strip().str.title()

X = df[features]
y = df[target]

if y.nunique() < 2 or y.value_counts().min() < 2:
    raise ValueError("Need at least two placement classes with two records each.")

# Preprocessing
preprocessor = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), numeric),
    ("categories", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Random Forest model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train and test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("MODEL TRAINED SUCCESSFULLY!")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print(classification_report(y_test, predictions, zero_division=0))

# Generate predictions
df["Predicted_Placement"] = model.predict(X)
df["Placement_Confidence"] = (
    model.predict_proba(X).max(axis=1) * 100
).round(2)

df.to_csv("placement_predictions.csv", index=False)

with open("placement_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Created placement_predictions.csv")
print("Created placement_model.pkl")
