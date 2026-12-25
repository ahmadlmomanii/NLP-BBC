"""BBC News Classifier - Streamlit interface.
Preprocessing and settings follow notebooks 02, 03 and 07.
"""
import html
import re
import unicodedata
from pathlib import Path

import altair as alt
import joblib
import scipy.sparse as sp
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "BBC News Train.csv"
MODEL_DIR = PROJECT_ROOT / "notebooks" / "models"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor"}
stemmer = PorterStemmer()


def preprocess(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text))).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(stemmer.stem(t) for t in text.split() if t not in STOP_WORDS)


STYLE = {
    "business": ("💼", "#0f9d58"), "entertainment": ("🎬", "#d6336c"),
    "politics": ("🏛️", "#7048e8"), "sport": ("⚽", "#f08c00"), "tech": ("💻", "#1c7ed6"),
}
EXAMPLES = {
    "business": "The company reported higher profits this year as its shares rose on the stock market. Analysts said strong sales and economic growth helped the firm, while the bank expects interest rates to stay unchanged.",
    "entertainment": "The actor won the best film award at the festival on Sunday night. The director thanked the cast, and the movie, which topped the box office, is expected to compete for more prizes this year.",
    "politics": "The prime minister faced questions in parliament as the opposition party attacked government plans before the general election. Ministers said the new law would be put to a vote next month.",
    "sport": "The striker scored two goals as the team won the league match on Saturday. The coach praised his players and said they were ready for the cup final against their rivals.",
    "tech": "The new software lets mobile phone users browse the internet faster. The technology firm said computer security was improved to protect people from viruses and spam email.",
}


@st.cache_resource(show_spinner="Loading the original trained models...")
def train_models():
    """Load the original Notebook 03/05 artifacts; do not retrain models."""
    vectorizer = joblib.load(MODEL_DIR / "vectorizer_bow_stemmed.joblib")
    models = {
        "Naive Bayes": joblib.load(MODEL_DIR / "bow_stemmed__naive_bayes.joblib"),
        "Logistic Regression": joblib.load(MODEL_DIR / "bow_stemmed__logistic_regression.joblib"),
        "Linear SVM": joblib.load(MODEL_DIR / "bow_stemmed__linear_svm.joblib"),
    }

    X_val_path = VALIDATION_DIR / "X_val_bow_stemmed.npz"
    y_val_path = VALIDATION_DIR / "y_val.csv"
    if not X_val_path.exists() or not y_val_path.exists():
        raise FileNotFoundError(
            "Validation files are missing. Put X_val_bow_stemmed.npz and y_val.csv "
            "inside data/validation/."
        )

    X_val = sp.load_npz(X_val_path)
    y_val = pd.read_csv(y_val_path)["Category"]

    if X_val.shape[1] != len(vectorizer.vocabulary_):
        raise ValueError("Validation features and saved vectorizer have different feature counts.")
    if len(y_val) != X_val.shape[0]:
        raise ValueError("Validation labels and validation features have different row counts.")

    scores, matrices = [], {}
    for name, model in models.items():
        if model.n_features_in_ != X_val.shape[1]:
            raise ValueError(f"{name} does not match the saved BoW Stemmed feature space.")
        pred = model.predict(X_val)
        scores.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, pred),
            "Macro-F1": f1_score(y_val, pred, average="macro"),
        })
        matrices[name] = confusion_matrix(y_val, pred, labels=model.classes_)

    df = pd.read_csv(DATA_PATH)
    return vectorizer, models, pd.DataFrame(scores), matrices, df


def top_words(model, X, vectorizer, label):
    """Words that pushed the model towards the predicted category."""
    i = list(model.classes_).index(label)
    weights = model.feature_log_prob_ if hasattr(model, "feature_log_prob_") else model.coef_
    contribution = X.toarray()[0] * (weights[i] - weights.mean(axis=0))
    words = vectorizer.get_feature_names_out()
    best = contribution.argsort()[::-1][:10]
    return pd.DataFrame([(words[j], contribution[j]) for j in best if contribution[j] > 0],
                        columns=["Word", "Impact"])


def bars(data, x, y, color):
    return alt.Chart(data).mark_bar(cornerRadius=5, color=color).encode(
        x=alt.X(x), y=alt.Y(y, sort="-x", title=None))


st.set_page_config(page_title="News Classifier", page_icon="📰", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#4c1d95,#1c7ed6,#0f9d8a);color:white;
padding:28px;border-radius:18px;text-align:center;margin-bottom:18px}
.hero h1{color:white;margin:0}
.result{color:white;padding:22px;border-radius:16px;text-align:center;font-size:30px;font-weight:700}
div.stButton>button{border-radius:12px;font-weight:600}
</style>
<div class="hero"><h1>📰 Smart News Classifier</h1>
<p>NLP project: classify BBC-style English news into 5 categories using the original trained models</p></div>""",
            unsafe_allow_html=True)

REQUIRED_PATHS = [
    DATA_PATH,
    MODEL_DIR / "vectorizer_bow_stemmed.joblib",
    MODEL_DIR / "bow_stemmed__naive_bayes.joblib",
    MODEL_DIR / "bow_stemmed__logistic_regression.joblib",
    MODEL_DIR / "bow_stemmed__linear_svm.joblib",
    VALIDATION_DIR / "X_val_bow_stemmed.npz",
    VALIDATION_DIR / "y_val.csv",
]
missing = [str(path.relative_to(PROJECT_ROOT)) for path in REQUIRED_PATHS if not path.exists()]
if missing:
    st.error("Missing required project files: " + ", ".join(missing))
    st.stop()

try:
    vectorizer, models, scores, matrices, df = train_models()
except Exception as exc:
    st.error(f"Could not load the original project artifacts: {exc}")
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.radio("Model", list(models))
    st.metric("Validation accuracy",
              f"{scores.set_index('Model').loc[model_name, 'Accuracy']:.2%}")
    st.metric("Articles in dataset", f"{len(df):,}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Classify", "📊 Model comparison", "🗂️ Dataset", "ℹ️ How it works"])

with tab1:
    st.write("**Try an example:**")
    for col, (cat, text) in zip(st.columns(5), EXAMPLES.items()):
        if col.button(f"{STYLE[cat][0]} {cat.title()}", width="stretch"):
            st.session_state.article = text
    article = st.text_area("News article (English)", key="article", height=200)
    st.caption(f"{len(article.split())} words")

    if st.button("🚀 Classify", type="primary", width="stretch"):
        cleaned = preprocess(article)
        X = vectorizer.transform([cleaned])
        if X.nnz == 0:
            st.warning("Not enough recognizable English words.")
        else:
            model = models[model_name]
            label = model.predict(X)[0]
            icon, color = STYLE[label]
            st.markdown(f'<div class="result" style="background:{color}">'
                        f'{icon} {label.upper()}</div>', unsafe_allow_html=True)
            if len(article.split()) < 50:
                st.info("Short text: the result may be less reliable.")

            st.subheader("All models")
            for col, (name, m) in zip(st.columns(3), models.items()):
                p = m.predict(X)[0]
                col.metric(name, f"{STYLE[p][0]} {p.title()}")

            left, right = st.columns(2)
            with left:
                st.subheader("Confidence")
                if hasattr(model, "predict_proba"):
                    probs = pd.DataFrame({"Category": model.classes_,
                                          "Probability": model.predict_proba(X)[0]})
                    st.altair_chart(alt.Chart(probs).mark_bar(cornerRadius=5).encode(
                        x=alt.X("Probability", axis=alt.Axis(format="%")),
                        y=alt.Y("Category", sort="-x", title=None),
                        color=alt.Color("Category", legend=None, scale=alt.Scale(
                            domain=list(STYLE), range=[c for _, c in STYLE.values()]))),
                        width="stretch")
                else:
                    st.write("Linear SVM does not give probabilities.")
            with right:
                st.subheader("Most influential words")
                st.altair_chart(bars(top_words(model, X, vectorizer, label),
                                     "Impact", "Word", color), width="stretch")

            with st.expander("🧹 Text after preprocessing (stemmed)"):
                st.write(cleaned)

with tab2:
    st.dataframe(scores.style.format({"Accuracy": "{:.2%}", "Macro-F1": "{:.2%}"}),
                 hide_index=True, width="stretch")
    st.altair_chart(bars(scores, "Accuracy", "Model", "#1c7ed6"), width="stretch")
    st.subheader(f"Confusion matrix: {model_name}")
    classes = models[model_name].classes_
    st.dataframe(pd.DataFrame(matrices[model_name],
                              index=[f"Actual {c}" for c in classes], columns=classes),
                 width="stretch")
    st.caption("Rows are the true category, columns are the prediction.")

with tab3:
    counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Articles")
    st.subheader("Articles per category")
    st.altair_chart(bars(counts, "Articles", "Category", "#0f9d8a"), width="stretch")
    st.dataframe(df[["Category", "Text"]].head(20), hide_index=True, width="stretch")

with tab4:
    st.markdown("""
1. **Cleaning**: lowercase, remove HTML, URLs and symbols.
2. **Stopword removal**: drop common words (but keep *not, no, nor*).
3. **Stemming**: Porter stemmer reduces words to their roots.
4. **Bag of Words**: count single words and word pairs.
5. **Classification**: Naive Bayes, Logistic Regression or Linear SVM.

**Limitation:** trained on older BBC articles, so short texts or new topics may be misclassified.
""")
