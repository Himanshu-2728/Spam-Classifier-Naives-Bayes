# Spam Classifier

A Python-based spam detection project that uses natural language processing and machine learning to classify text messages and emails as spam or ham.

## Overview

This project demonstrates a complete machine learning pipeline for text classification. It focuses on preparing message data, extracting meaningful text features, training models, and evaluating performance using standard metrics.

## Features

- Spam vs ham classification for short text messages
- Text preprocessing with normalization and punctuation removal
- Feature extraction using CountVectorizer
- Support for n-gram features (unigrams and bigrams)
- Model comparison between Multinomial Naive Bayes 
- Evaluation with accuracy

## Tech Stack

- Python
- scikit-learn
- pandas
- NumPy
- Jupyter Notebook / Python script

## Pipeline

1. Data loading
2. Text preprocessing
   - Lowercasing
   - Removing punctuation
   - Tokenization
3. Feature extraction
   - Bag-of-words with `CountVectorizer`
4. Train-test split
5. Model training and evaluation
6. Prediction and analysis

## Models Used

- Multinomial Naive Bayes

## Challenges Faced

- Managing vocabulary size with text datasets
- Avoiding high memory usage from large feature matrices
- Understanding when accuracy is insufficient as a single performance metric

## Learnings

- Dataset quality is often more important than the choice of model
- Sparse matrices help keep memory usage manageable

## Example Predictions

```python
sample_text = "Congratulations! You have won a free gift card. Claim now."
# model.predict([sample_text])
# result -> 'spam'
```

```python
sample_text = "Can we reschedule our meeting for tomorrow afternoon?"
# model.predict([sample_text])
# result -> 'ham'
```

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the training script or notebook:

```bash
python main.py
```

3. Review the evaluation metrics and sample predictions.

## Future Improvements

- Add support for a web interface or API for live predictions
- Experiment with additional models like SVM, Random Forest, or deep learning
- Improve preprocessing with stopword removal and stemming/lemmatization
- Add cross-validation and hyperparameter tuning
- Expand the dataset with more recent or diverse spam samples
