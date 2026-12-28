import string

import nltk  # type: ignore
from nltk.corpus import stopwords  # type: ignore
from nltk.stem.porter import PorterStemmer  # type: ignore

# Data that NLTK needs: punkt_tab for word_tokenize, stopwords for filtering
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

ps = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))  # build once, much faster


def transform_text(text):
    # Lower case + tokenization
    words = nltk.word_tokenize(text.lower())

    # Remove special characters
    words = [w for w in words if w.isalnum()]

    # Remove stopwords and punctuation
    words = [w for w in words if w not in STOP_WORDS and w not in string.punctuation]

    # Stemming
    return " ".join(ps.stem(w) for w in words)
