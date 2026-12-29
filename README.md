# 📩 SMS Spam Classifier

A machine learning app that predicts whether an SMS message is **spam** or **not spam (ham)**. It uses TF-IDF features with a **Multinomial Naive Bayes** model and a **Streamlit** interface.

## 🚀 Live demo

**Try the app:** [shivalabs-sms-spam-classifier.streamlit.app](https://shivalabs-sms-spam-classifier.streamlit.app/)

## Features

- Type or paste a message and get an instant prediction
- See the model's spam probability
- Same text preprocessing in the app as in the training notebook

## How it works

1. **Clean the text:** lower case, tokenize, remove special characters and stopwords, then stem
2. **Vectorize:** convert the cleaned text to numbers with TF-IDF, using the 3,000 most frequent words
3. **Predict:** classify with Multinomial Naive Bayes

## Results

Measured on a test split of 20% (1,034 messages):

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 97.1%  |
| Precision | 100.0% |
| Recall    | 78.3%  |

No legitimate message in the test split was marked as spam, but about 2 in 10 spam messages were missed.

## Project structure

| File                       | Purpose                                  |
|----------------------------|------------------------------------------|
| `app.py`                   | Streamlit app                            |
| `preprocess.py`            | Text preprocessing function              |
| `SMS_SPAM_Detection.ipynb` | Data cleaning, EDA and model training    |
| `model.pkl`                | Trained Naive Bayes model                |
| `vectorizer.pkl`           | Fitted TF-IDF vectorizer                 |
| `spam.csv`                 | Dataset                                  |
| `requirements.txt`         | Python dependencies                      |

## Run locally

```bash
git clone https://github.com/shivainlabs/SMS-Spam-Classifier.git
cd SMS-Spam-Classifier
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Trained only on English SMS messages
- The dataset is old, so newer scams (such as phishing links) can be missed

## Dataset credit

This project uses the **SMS Spam Collection** dataset, downloaded from Kaggle:
[SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

The dataset was originally published in the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

**Citation:**

> Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. *Proceedings of the 2011 ACM Symposium on Document Engineering (DocEng '11)*.
