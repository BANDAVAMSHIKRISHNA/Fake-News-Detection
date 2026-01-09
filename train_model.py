import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# ----------------------------------
# Load datasets
# ----------------------------------
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

# Labels
fake["label"] = 1   # FAKE
real["label"] = 0   # REAL

# Use ONLY article text
fake["content"] = fake["text"].astype(str)
real["content"] = real["text"].astype(str)

data = pd.concat([fake, real], axis=0)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# ----------------------------------
# Clean text
# ----------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["content"] = data["content"].apply(clean_text)

X = data["content"]
y = data["label"]

print("\nLabel distribution:\n", y.value_counts())

# ----------------------------------
# TF-IDF
# ----------------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=5
)

X_tfidf = vectorizer.fit_transform(X)

# ----------------------------------
# Train-test split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Train Naive Bayes (KEY FIX)
# ----------------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ----------------------------------
# Evaluate
# ----------------------------------
y_pred = model.predict(X_test)
print("\nMODEL PERFORMANCE\n")
print(classification_report(y_test, y_pred))

# ----------------------------------
# Save model
# ----------------------------------
with open("fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Fake News Detection model trained successfully")
