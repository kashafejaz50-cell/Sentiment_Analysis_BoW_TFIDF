import sys
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Add src to path
sys.path.append(os.path.abspath("../src"))

from utils import load_dataset
from preprocessing import preprocess_text
from feature_extraction import tfidf_features


def train_tfidf_model():

    # Load dataset
    df = load_dataset()

    # Preprocessing
    df['clean_review'] = df['review'].apply(preprocess_text)

    # TF-IDF features
    X_tfidf, vectorizer = tfidf_features(df['clean_review'])

    y = df['sentiment']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # ----------------------------
    # SAVE MODEL PROPERLY
    # ----------------------------

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RESULTS_DIR = os.path.join(BASE_DIR, "results")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    joblib.dump(model, os.path.join(RESULTS_DIR, "tfidf_model.pkl"))
    joblib.dump(vectorizer, os.path.join(RESULTS_DIR, "tfidf_vectorizer.pkl"))

    print("TF-IDF model trained and saved successfully!")


if __name__ == "__main__":
    train_tfidf_model()