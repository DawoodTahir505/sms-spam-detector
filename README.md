# SMS Spam Detector

A machine learning web app that classifies SMS messages as **spam** or **not spam**.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sms-spam-detector01.streamlit.app)

## Demo

**Spam message**

![Spam result](spam.png.png)


**Normal message**

![Not spam result](not-spam.png.png)

## How it works

1. **Clean:** 5,572 messages, 5,169 after removing duplicates.
2. **Preprocess:** lowercase, tokenize, remove stop words and punctuation, stem.
3. **Vectorize:** TF-IDF with 3,000 features.
4. **Classify:** Multinomial Naive Bayes.

## Results

Measured on a 20% test set.

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 96.7%  |
| Precision | 100%   |
| Recall    | 75.4%  |

## Tech stack

Python, scikit-learn, NLTK, pandas, Streamlit

## Run locally

```bash
git clone https://github.com/USERNAME/sms-spam-detector.git
cd sms-spam-detector
pip install -r requirements.txt
streamlit run app.py
```

To run the notebook, also install:

```bash
pip install notebook pandas matplotlib seaborn wordcloud xgboost
```

## Project structure

```
├── app.py                    # Streamlit app
├── sms-spam-detection.ipynb  # Analysis and model training
├── model.pkl                 # Trained model
├── vectorizer.pkl            # Fitted TF-IDF vectorizer
├── spam.csv                  # Dataset
├── requirements.txt
└── screenshots/
```
