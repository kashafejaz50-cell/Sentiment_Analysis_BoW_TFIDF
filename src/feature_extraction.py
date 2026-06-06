from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# --------------------------
# BAG OF WORDS (BoW)
# --------------------------
def bow_features(corpus):

    vectorizer = CountVectorizer(max_features=5000)

    X = vectorizer.fit_transform(corpus)

    return X, vectorizer


# --------------------------
# TF-IDF
# --------------------------
def tfidf_features(corpus):

    vectorizer = TfidfVectorizer(max_features=5000)

    X = vectorizer.fit_transform(corpus)

    return X, vectorizer