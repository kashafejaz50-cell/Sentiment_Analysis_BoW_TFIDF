# Comparative Sentiment Analysis using Bag of Words and TF-IDF

## Project Overview

This project implements a complete Sentiment Analysis system using Natural Language Processing (NLP) and Machine Learning techniques. The objective is to classify movie reviews as either **Positive** or **Negative** and compare the performance of two popular feature extraction methods:

- Bag of Words (BoW)
- TF-IDF (Term Frequency – Inverse Document Frequency)

Both feature extraction techniques were evaluated using a Logistic Regression classifier.

---

## Objectives

- Apply NLP preprocessing techniques to textual data.
- Implement tokenization, stop-word removal, and lemmatization.
- Convert text into numerical features using BoW and TF-IDF.
- Train sentiment classification models.
- Evaluate and compare model performance.
- Analyze important features contributing to predictions.
- Test the model on custom reviews.

---

## Dataset

### NLTK Movie Reviews Corpus

The project uses the NLTK Movie Reviews Dataset.

Dataset Statistics:

- Total Reviews: 2000
- Positive Reviews: 1000
- Negative Reviews: 1000

The dataset contains movie reviews labeled as positive or negative and is commonly used for sentiment analysis research.

Dataset Source:

https://www.nltk.org/book/ch06.html

---

## Project Structure

```text
SENTIMENT_ANALYSIS/
│
├── data/
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── train_bow.py
│   ├── train_tfidf.py
│   ├── evaluation.py
│   └── utils.py
│
├── notebooks/
│   └── sentiment_analysis.ipynb
│
├── results/
│   ├── bow_model.pkl
│   ├── bow_vectorizer.pkl
│   ├── tfidf_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## NLP Preprocessing Pipeline

The following preprocessing steps were applied:

1. Lowercasing
2. Removal of punctuation
3. Removal of special characters
4. Tokenization
5. Stop-word removal
6. Lemmatization

These steps help clean and normalize the text before feature extraction.

---

## Feature Extraction

### 1. Bag of Words (BoW)

Bag of Words converts text into numerical vectors based on word frequency.

Results:

- Vocabulary Size: 5000
- Feature Matrix Shape: (2000, 5000)

### 2. TF-IDF

TF-IDF assigns importance weights to words based on their frequency within a document and across the entire corpus.

Results:

- Vocabulary Size: 5000
- Feature Matrix Shape: (2000, 5000)

---

## Model Training

A Logistic Regression classifier was trained separately on:

- Bag of Words features
- TF-IDF features

Dataset split:

- Training Set: 80%
- Testing Set: 20%

---

## Model Evaluation

### Performance Comparison

| Metric | BoW | TF-IDF |
|----------|----------|----------|
| Accuracy | 0.8275 | 0.8300 |
| Precision | 0.8204 | 0.8308 |
| Recall | 0.8408 | 0.8308 |
| F1 Score | 0.8305 | 0.8308 |

### Observations

- Both models achieved strong performance.
- TF-IDF slightly outperformed Bag of Words.
- TF-IDF produced better precision and overall balance.
- Logistic Regression proved effective for sentiment classification.

---

## Feature Importance Analysis

The TF-IDF model was analyzed to identify the most influential words.

### Analysis Performed

- Top 10 Positive Words
- Top 10 Negative Words
- Visualization of important features

This helps explain how the model makes sentiment predictions.

---

## Custom Review Prediction

The trained TF-IDF model was tested on five custom reviews.

For each review, the system displays:

- Original Review
- Predicted Sentiment
- Prediction Confidence

This demonstrates the model's ability to classify unseen text.

---

## Technologies Used

- Python
- NLTK
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Joblib
- Jupyter Notebook

---

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis.git
```

### Move into Project Folder

```bash
cd sentiment-analysis
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Train Bag of Words Model

```bash
python src/train_bow.py
```

### Train TF-IDF Model

```bash
python src/train_tfidf.py
```

### Open Notebook

```bash
jupyter notebook
```

Then open:

```text
notebooks/sentiment_analysis.ipynb
```

---

## Results

The comparison showed that TF-IDF achieved slightly better performance than Bag of Words.

Final Recommendation:

**TF-IDF is recommended for real-world sentiment analysis applications because it considers word importance and generally produces better classification performance.**

---

## Screenshots

Add screenshots of:

- Dataset exploration
- Preprocessing steps
- BoW results
- TF-IDF results
- Evaluation metrics
- Comparison table
- Feature importance graphs
- Custom review predictions

---

## Author

Programming for AI Assignment #4

Comparative Sentiment Analysis using Bag of Words and TF-IDF

Bachelor of Science in Artificial Intelligence (BSAI)

---

## GitHub Repository

Replace this link with your actual repository URL after uploading:

https://github.com/YOUR_USERNAME/sentiment-analysis