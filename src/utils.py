import pandas as pd
from nltk.corpus import movie_reviews

def load_dataset():

    documents = []

    for category in movie_reviews.categories():

        for fileid in movie_reviews.fileids(category):

            review = movie_reviews.raw(fileid)

            documents.append(
                [review, category]
            )

    df = pd.DataFrame(
        documents,
        columns=['review', 'sentiment']
    )

    return df