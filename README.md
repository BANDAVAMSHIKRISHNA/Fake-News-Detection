# 📰 Fake News Detection System

## 📌 Project Overview
This project is a Machine Learning based Fake News Detection System that classifies news articles as **Fake** or **Real**.
It uses Natural Language Processing (NLP) techniques and a supervised learning model trained on labeled news data.

---
## ❓ Problem Statement
With the rapid spread of information on the internet and social media, fake news has become a serious issue.
Fake news can mislead people, create panic, and influence public opinion.
Manually verifying news is time-consuming, so an automated system is required to identify fake news accurately.

## ⚙️ How the System Works
1. The user enters a news article as input.
2. The text is cleaned by removing special characters and converting it to lowercase.
3. TF-IDF vectorization is applied to convert text into numerical features.
4. A trained Multinomial Naive Bayes model predicts whether the news is Fake or Real.
5. The system displays the result along with a confidence score.

## 📈 Model Performance
- Algorithm: Multinomial Naive Bayes
- Feature Extraction: TF-IDF
- Accuracy Achieved: ~94%
- The model performs well on both fake and real news articles.

## 🖼 Screenshots
Below are sample screenshots of the Fake News Detection System showing predictions for fake and real news articles.

- Home page of the application
- Fake news prediction output
- Real news prediction output

## 🚀 Future Enhancements
- Integrate deep learning models like LSTM or BERT for better accuracy
- Support multilingual fake news detection
- Add URL-based news verification
- Improve confidence estimation
- Deploy the application on cloud platforms


## 🚀 Features
- Detects fake and real news articles
- Uses TF-IDF for text feature extraction
- Trained using Multinomial Naive Bayes
- Displays prediction confidence
- Simple and interactive web interface using Streamlit

---

## 🛠 Tech Stack
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Streamlit

---

## 📂 Dataset
- Fake.csv — Fake news articles
- True.csv — Real news articles

---

## ▶️ How to Run the Project

### 1. Install dependencies
```bash
pip install pandas scikit-learn streamlit
## 👨‍💻 Author
Banda Vamshikrishna  
B.Tech CSE (AI)
Email:bandavamshikrishna
 From Parul University