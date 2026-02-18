import streamlit as st
import joblib
import re
import nltk
import spacy
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="News Classifier & Summarizer",
    page_icon="📰",
    layout="centered"
)

# ── Load resources (cached so they load only once) ───────────────────────────
@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

@st.cache_resource
def load_model_artifacts():
    model   = joblib.load("model.pkl")
    tfidf   = joblib.load("tfidf.pkl")
    classes = joblib.load("classes.pkl")
    return model, tfidf, classes

@st.cache_resource
def load_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet",   quiet=True)
    return WordNetLemmatizer()

nlp            = load_nlp()
model, tfidf, classes = load_model_artifacts()
lemmatizer     = load_nltk()
stop_words     = set(stopwords.words("english"))

# ── Helper: text preprocessing (mirrors notebook pipeline) ───────────────────
def preprocess(text: str) -> str:
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower().split()
    text = [lemmatizer.lemmatize(w) for w in text if w not in stop_words]
    return " ".join(text)

# ── Helper: extractive summarization ─────────────────────────────────────────
def extractive_summarize(text: str, num_sentences: int = 3) -> str:
    if not isinstance(text, str) or not text.strip():
        return text

    doc = nlp(text)

    word_freq = Counter(
        token.text.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space
    )

    if not word_freq:
        return text

    max_freq = max(word_freq.values())
    word_freq = {w: f / max_freq for w, f in word_freq.items()}

    sentences = list(doc.sents)
    sentence_scores = {
        sent: sum(word_freq.get(t.text.lower(), 0) for t in sent)
        for sent in sentences
    }

    top_sentences = sorted(
        sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences],
        key=lambda s: s.start,
    )

    return " ".join(s.text.strip() for s in top_sentences)

# ── Helper: classify ──────────────────────────────────────────────────────────
def classify(text: str):
    processed  = preprocess(text)
    features   = tfidf.transform([processed])
    prediction = model.predict(features)[0]          # one-hot array
    proba      = model.predict_proba(features)[0]    # probability per class

    # Map back to class labels
    pred_classes = [classes[i] for i, v in enumerate(prediction) if v == 1]
    if not pred_classes:                             # fallback: argmax
        pred_classes = [classes[proba.argmax()]]

    confidence = {classes[i]: round(float(p) * 100, 2) for i, p in enumerate(proba)}
    return pred_classes, confidence

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📰 News Classifier & Summarizer")
st.markdown("Paste any news article below to get an **extractive summary** and its **category classification.** \n Currently classifies only Sport & Business News.")

st.divider()

news_input = st.text_area(
    label="✍️ Enter news article text:",
    placeholder="Paste your news article here...",
    height=250
)

num_sentences = st.slider("Summary length (number of sentences)", min_value=1, max_value=10, value=3)

analyze_btn = st.button("🔍 Analyze", use_container_width=True, type="primary")

if analyze_btn:
    if not news_input.strip():
        st.warning("Please enter some news text before clicking Analyze.")
    else:
        with st.spinner("Processing..."):
            summary            = extractive_summarize(news_input, num_sentences)
            pred_classes, conf = classify(news_input)

        # ── Summary ──────────────────────────────────────────────────────────
        st.subheader("📝 Extractive Summary")
        st.info(summary)

        orig_words    = len(news_input.split())
        summary_words = len(summary.split())
        compression   = round(summary_words / orig_words * 100, 1) if orig_words else 0

        col1, col2, col3 = st.columns(3)
        col1.metric("Original",    f"{orig_words} words")
        col2.metric("Summary",     f"{summary_words} words")
        col3.metric("Compression", f"{compression}%")

        st.divider()

        # ── Classification ───────────────────────────────────────────────────
        st.subheader("🏷️ Classification")
        for cls in pred_classes:
            st.success(f"**Predicted Category:** {cls}")

        st.subheader("📊 Confidence Scores")
        for label, score in sorted(conf.items(), key=lambda x: x[1], reverse=True):
            st.progress(int(score), text=f"{label}: {score}%")

st.divider()
st.caption("Built with spaCy · scikit-learn · Streamlit")
