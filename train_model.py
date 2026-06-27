import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import time

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os


print("=" * 60)
print("SECDOC ML MODEL TRAINING - V3")
print("=" * 60)

# Load dataset
df = pd.read_csv("datasets/metadata_dataset_v4_20000.csv")

print("\nDataset Loaded Successfully!")

print("\nShape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df["classification"].value_counts())


print("\n" + "="*60)
print("Preparing Features and Labels")
print("="*60)

# Features (X)
X = df.drop("classification", axis=1)

# Target (y)
y = df["classification"]

print("\nFeature Columns:")
print(X.columns)

print("\nTarget Column:")
print(y.name)

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFirst 5 Labels:")
print(y.head())


# Encode categorical feature columns
feature_encoders = {}

for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        feature_encoders[col] = le

# Encode target labels
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

print("\nEncoded Features:")
print(X.head())

print("\nEncoded Target Labels:")
print(y[:10])

print("\nClass Mapping:")
for i, label in enumerate(target_encoder.classes_):
    print(i, "->", label)

    from sklearn.model_selection import train_test_split

print("\n" + "="*60)
print("Splitting Dataset")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples :", len(X_train))
print("Testing samples  :", len(X_test))



print("\n" + "="*60)
print("Training Random Forest")
print("="*60)

start = time.time()

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

end = time.time()

print("\nTraining Completed")
print("Training Time : %.2f seconds" % (end-start))


print("\n" + "="*60)
print("Model Evaluation")
print("="*60)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Accuracy : {:.2f}%".format(accuracy*100))

print("\nClassification Report")
print(classification_report(y_test, pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))


os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/file_classifier_v3.pkl")
joblib.dump(feature_encoders, "models/feature_encoders.pkl")
joblib.dump(target_encoder, "models/target_encoder.pkl")

print("\nModel Saved Successfully!")