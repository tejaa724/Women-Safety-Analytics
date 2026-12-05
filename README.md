
# 🛡️ Women Safety Analytics

## Project Overview
Women Safety Analytics is an educational
Machine Learning and NLP based text
classification application.

It analyzes text messages and predicts
their learned categories using a
Logistic Regression model.

## Technologies Used
- Python
- Machine Learning
- Natural Language Processing
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Pandas

## Project Structure

Women_Safety_Analytics/
│
├── dataset/
│   └── cleaned_women_safety.csv
│
├── models/
│   ├── women_safety_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── src/
│   └── model_training.py
│
├── app.py
├── requirements.txt
└── README.md

## Installation

Install required libraries:

pip install -r requirements.txt

## Run Application

streamlit run app.py

## Model Details
Algorithm: Logistic Regression
Feature Extraction: TF-IDF

## Limitations
- Predictions depend on training data.
- Model may produce incorrect classifications.
- Text classification does not establish
  whether a real-world situation is dangerous.
- This application is not an emergency
  response or safety monitoring service.

## Disclaimer
This project is developed for educational
and academic purposes only.
