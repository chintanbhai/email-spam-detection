import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import os


csv_path = os.path.join(os.path.dirname(__file__), 'fraud_email_.csv')

try:
    df = pd.read_csv(csv_path)
    print(f"Dataset loaded successfully! Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Class distribution:\n{df['Class'].value_counts()}")
    
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    df = df.dropna()
    print(f"After removing missing values, shape: {df.shape}")
    
except FileNotFoundError:
    print(f"Error: Could not find the CSV file at {csv_path}")
    exit(1)
except Exception as e:
    print(f"Error loading CSV file: {e}")
    exit(1)

X_train, X_test, y_train, y_test = train_test_split(
    df['Text'], df['Class'], test_size=0.2, stratify=df['Class']
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"Feature matrix shape: {X_train_vec.shape}")

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

model_path = os.path.join(os.path.dirname(__file__), 'fraud_model.joblib')
vectorizer_path = os.path.join(os.path.dirname(__file__), 'vectorizer.joblib')

joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

print(f"\nModel saved to: {model_path}")
print(f"Vectorizer saved to: {vectorizer_path}")
print("\nTraining completed successfully!") 