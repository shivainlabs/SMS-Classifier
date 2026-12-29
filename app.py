import pickle
from pathlib import Path

import streamlit as st  # type: ignore

from preprocess import transform_text

# Folder that contains this file, so the app works from any location
BASE_DIR = Path(__file__).parent

SPAM_EXAMPLES = [
    "WINNER!! You have won a free prize of 900 pounds. Call 09061701461 now to claim.",
    "URGENT! Your mobile number has won a 2000 cash award. Call 09061790121 to claim now.",
    "Free entry in our weekly competition to win tickets! Text WIN to 80086 now. Reply STOP to opt out.",
]

NOT_SPAM_EXAMPLES = [
    "Are we still meeting for lunch tomorrow?",
    "Hey, I'm running late. I'll be home by 8, don't wait for me.",
    "Can you send me the notes from today's class?",
]

# Scam-like messages that this model gets wrong
MISSED_EXAMPLES = [
    "Your account is locked. Click this link to verify your password.",
    "Your parcel is waiting. Pay the delivery fee using this link to receive it.",
]


@st.cache_resource  # load the files only once, not on every click
def load_artifacts():
    with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩")

tfidf, model = load_artifacts()

# ---------- Introduction ----------
st.title("📩 SMS Spam Classifier")
st.write(
    "This app guesses whether a text message is **spam** (unwanted ads, fake prizes) "
    "or **not spam** (a normal message)."
)
st.info(
    "This is a learning project and it can be wrong. It was trained on **old, English SMS messages**, "
    "so many newer scams get through. **\"Not Spam\" does not mean a message is safe.**"
)

# ---------- Prediction ----------
st.subheader("Check a message")
input_sms = st.text_area("Enter an English message", height=150)

if st.button("Predict", type="primary"):
    if not input_sms.strip():
        st.warning("Please enter a message first.")
    else:
        # 1. Preprocess (same steps as in the notebook)
        transformed_sms = transform_text(input_sms)

        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms])

        # nnz = number of words in the message that the model knows
        if vector_input.nnz == 0:
            st.warning(
                "I don't recognise any words in this message, so I can't judge it. "
                "Try a full sentence in English."
            )
        else:
            # 3. Predict (0 = ham, 1 = spam)
            result = model.predict(vector_input)[0]
            spam_probability = model.predict_proba(vector_input)[0][1]

            # 4. Display
            if result == 1:
                st.error("🚨 Spam")
            else:
                st.success("✅ Not Spam")

            st.caption(
                f"Model's spam probability: {spam_probability:.1%} "
                "(50% or more is marked as spam)"
            )

# ---------- Examples ----------
st.subheader("Try an example")
st.write("Use the copy icon on a message, paste it in the box above and click **Predict**.")

spam_tab, ham_tab, missed_tab = st.tabs(["🚨 Spam", "✅ Not Spam", "⚠️ Model gets these wrong"])

with spam_tab:
    for message in SPAM_EXAMPLES:
        st.code(message, language=None, wrap_lines=True)

with ham_tab:
    for message in NOT_SPAM_EXAMPLES:
        st.code(message, language=None, wrap_lines=True)

with missed_tab:
    st.write("These look like scams, but the model says **Not Spam**.")
    for message in MISSED_EXAMPLES:
        st.code(message, language=None, wrap_lines=True)

# ---------- Beginner guide ----------
st.subheader("Beginner's guide")

with st.expander("How does it work?"):
    st.markdown(
        """
1. **Clean:** the message is made lower case and split into words. Symbols and common words
   (like *the* and *is*) are removed, and words are cut to their root (*winning* becomes *win*).
2. **Convert to numbers:** TF-IDF gives each word a score based on how important it is.
3. **Predict:** a Naive Bayes model compares the words with what it saw in spam and normal messages.

The model does not read or understand the message. It only looks at which words appear.
"""
    )

with st.expander("What data was it trained on?"):
    st.markdown(
        """
The [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
from UCI, downloaded from Kaggle. It was published in 2011.

After removing duplicates there are **5,169 messages**: 4,516 normal and 653 spam.
80% were used for training and 20% for testing.
"""
    )

with st.expander("How often is it right?"):
    st.markdown(
        """
On 1,034 test messages that the model did not learn from:

- **Accuracy 97.1%:** how many messages it labelled correctly.
- **Precision 100%:** when it said spam, how often it really was spam.
- **Recall 78.3%:** how much of the real spam it caught. About 2 in 10 spam messages were missed.

These scores are for messages like the ones in the dataset. Expect worse results on today's messages.
"""
    )

with st.expander("Why can it be wrong?"):
    st.markdown(
        """
- Scams have changed since the data was collected.
- It does not open or check links, phone numbers or senders.
- It does not understand other languages or Hinglish well.
- Very short messages give it little to go on.

If a message asks for money, a password or an OTP, check with the company or person directly.
"""
    )

with st.expander("Glossary"):
    st.markdown(
        """
| Word | Meaning |
|---|---|
| **Spam** | An unwanted message, such as an ad or a fake prize |
| **Ham** | A normal, wanted message (the opposite of spam) |
| **Dataset** | The collection of examples used to teach and test the model |
| **Training** | Letting the model learn patterns from examples |
| **TF-IDF** | A way of turning words into numbers |
| **Naive Bayes** | A simple model that uses word probabilities to choose a label |
| **Probability** | How likely the model thinks the message is spam |
"""
    )
