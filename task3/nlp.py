"""
NLP Text Classification Task
----------------------------
Performs sentiment analysis on the IMDb dataset using Logistic Regression
and Naive Bayes. Includes preprocessing (lowercasing, stopword removal,
lemmatization), TF-IDF vectorization, model training, and evaluation.
"""

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

# Download NLTK resources (first run only)
nltk.download("stopwords")
nltk.download("wordnet")

# Load dataset
imdb_df = pd.read_csv(r"C:\Users\Acer\OneDrive\Desktop\IMDB_Dataset.csv")
imdb_df = imdb_df.rename(columns={"review": "Review", "sentiment": "Sentiment"})

print("\nClass distribution:")
print(imdb_df["Sentiment"].value_counts())

# Text preprocessing
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

imdb_df["Clean_Review"] = imdb_df["Review"].apply(preprocess_text)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=5000)
features = vectorizer.fit_transform(imdb_df["Clean_Review"])
labels = imdb_df["Sentiment"]

# Train-test split
features_train, features_test, labels_train, labels_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

# Train models
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(features_train, labels_train)
pred_logistic = logistic_model.predict(features_test)

nb_model = MultinomialNB()
nb_model.fit(features_train, labels_train)
pred_nb = nb_model.predict(features_test)

# Evaluation
print("\n--- Logistic Regression ---")
print(classification_report(labels_test, pred_logistic))
print("Confusion Matrix:\n", confusion_matrix(labels_test, pred_logistic))

print("\n--- Naive Bayes ---")
print(classification_report(labels_test, pred_nb))
print("Confusion Matrix:\n", confusion_matrix(labels_test, pred_nb))
