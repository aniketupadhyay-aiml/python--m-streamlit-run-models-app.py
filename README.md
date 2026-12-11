# python--m-streamlit-run-models-app.py
FAKE NEWS DETECTION PROJECT PY

# Fake News Detection System

## Project Overview

The Fake News Detection System is a Machine Learning and Natural Language Processing project designed to classify news articles as REAL or FAKE.

The application analyses textual patterns in news articles using a trained machine learning model and provides predictions through an interactive Streamlit web interface.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Machine Learning
- Streamlit
- Joblib

## Machine Learning Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Text preprocessing
5. TF-IDF feature extraction
6. Model training
7. Model evaluation
8. Model saving using Joblib
9. Streamlit application development
10. News classification and prediction

## Application Features

- Interactive news article input
- REAL/FAKE news classification
- Prediction probability scores
- Prediction history
- Reset article functionality
- Clear prediction history
- Download prediction history

## Project Structure

```text
Fake_News_Detection_App/
│
├── models/
│   ├── app.py
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run models/app.py
```

### 4. Open the application

Open the local URL displayed in your terminal.

## Project Objective

The main objective is to demonstrate how Machine Learning and NLP can be applied to text classification and how a trained model can be integrated into an interactive application.

## Limitations

The system identifies patterns learned from its training dataset. Its predictions do not independently verify whether a news article is factually accurate.

## Live Demo

Try the application here:

(https://fake-news-detection-py.streamlit.app/)

## Author

BCA – Artificial Intelligence and Machine Learning Student
