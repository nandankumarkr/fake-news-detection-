import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# 2. Assign labels
fake["label"] = 0
real["label"] = 1

# 3. Combine datasets
data = pd.concat([fake, real], ignore_index=True)

# 4. Combine title and article text
data["content"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)

# 5. Remove unnecessary columns
data = data[["content", "label"]].dropna()

# 6. Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# 7. Split features and labels
X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    max_features=50000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 9. Train ML model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

# 10. Evaluate model
predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 11. Save model and vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel and Vectorizer Saved Successfully!")


train_model.py
