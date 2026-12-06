
import streamlit as st
import joblib
import re

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="Women Safety Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# CUSTOM DESIGN
# --------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #F5F3EA;
    color: #252B28;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background-color: #173D32;
}

[data-testid="stSidebar"] * {
    color: #F5F3EA !important;
}

.hero {
    background: linear-gradient(120deg, #173D32, #285B48);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
    color: #FFFFFF;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #E4EBDD;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    color: #173D32;
    font-size: 23px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 12px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E1E5DA;
    border-radius: 14px;
    padding: 19px;
    min-height: 110px;
}

.metric-label {
    color: #6B756D;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #173D32;
    font-size: 23px;
    font-weight: 750;
    margin-top: 9px;
}

.input-card {
    background: #FFFFFF;
    border: 1px solid #E1E5DA;
    border-radius: 16px;
    padding: 22px;
}

.result-card {
    background: #FFFFFF;
    border: 1px solid #D8E2D5;
    border-left: 6px solid #C69B45;
    border-radius: 14px;
    padding: 22px;
    margin-top: 20px;
}

.result-label {
    color: #6B756D;
    font-size: 13px;
    font-weight: 700;
}

.result-value {
    color: #173D32;
    font-size: 27px;
    font-weight: 800;
    margin-top: 6px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #173D32;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #285B48;
    color: white;
    border: none;
}

textarea {
    border-radius: 10px !important;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E5DA;
    padding: 15px;
    border-radius: 12px;
}

hr {
    border-color: #DDE2D7;
}

.footer {
    color: #788078;
    text-align: center;
    font-size: 12px;
    padding-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# TEXT PREPROCESSING
# --------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------------
# LOAD MODEL
# --------------------------------
@st.cache_resource
def load_resources():
    return joblib.load("models/women_safety_model.pkl")

try:
    model = load_resources()
except Exception:
    st.error("Model could not be loaded. Check your models folder.")
    st.stop()

# --------------------------------
# SIDEBAR
# --------------------------------
with st.sidebar:
    st.markdown("# 🛡️ WSA")
    st.caption("WOMEN SAFETY ANALYTICS")
    st.divider()

    st.markdown("### Project Overview")
    st.write("Artificial Intelligence")
    st.write("Natural Language Processing")
    st.write("Machine Learning")

    st.divider()

    st.markdown("### Technologies")
    st.write("Python")
    st.write("TF-IDF")
    st.write("Logistic Regression")
    st.write("Streamlit")

    st.divider()

    st.markdown("### Categories")
    st.write("🟢 Safe")
    st.write("🟠 Harassment")
    st.write("🔴 Threat")
    st.write("🟡 Needs Context")

    st.divider()
    st.caption("Academic Project | Educational Prototype")

# --------------------------------
# HEADER
# --------------------------------
st.markdown("""
<div class="hero">
    <h1>🛡️ Women Safety Analytics</h1>
    <p>Intelligent text classification using Machine Learning and NLP</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------
# DASHBOARD METRICS
# --------------------------------
st.markdown('<div class="section-title">Project Dashboard</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MACHINE LEARNING</div>
        <div class="metric-value">Logistic Regression</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">FEATURE EXTRACTION</div>
        <div class="metric-value">TF-IDF</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">CLASSIFICATION TYPES</div>
        <div class="metric-value">04 Categories</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

st.info(
    "Educational prototype only. Model predictions cannot determine "
    "real-world danger or replace human judgment or emergency services."
)

# --------------------------------
# MESSAGE INPUT
# --------------------------------
st.markdown(
    '<div class="section-title">Message Analysis</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="input-card">', unsafe_allow_html=True)

st.write("Enter an English text message for classification.")

with st.form("analysis_form"):
    message = st.text_area(
        "Your Message",
        placeholder="Type your message here...",
        height=130,
        max_chars=1000
    )

    submitted = st.form_submit_button("🔍 Analyze Message")

st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------
# PREDICTION
# --------------------------------
if submitted:

    if not message.strip():
        st.warning("Please enter a message.")

    elif len(message.strip()) < 3:
        st.warning("Please enter a longer message.")

    else:
        cleaned_message = clean_text(message)

        if not cleaned_message:
            st.warning("Please enter valid English text.")

        else:
            try:
                prediction = model.predict([cleaned_message])[0]
                probabilities = model.predict_proba([cleaned_message])[0]

                st.markdown("---")
                st.markdown(
                    '<div class="section-title">Analysis Result</div>',
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">PREDICTED CATEGORY</div>
                    <div class="result-value">{prediction}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("### Category-wise Model Scores")

                classes = model.named_steps["classifier"].classes_

                score_columns = st.columns(2)

                for i, (label, score) in enumerate(
                    zip(classes, probabilities)
                ):
                    with score_columns[i % 2]:
                        st.metric(label, f"{score:.2%}")
                        st.progress(float(score))

                st.caption(
                    "Scores represent the model's learned category "
                    "scores. They are not real-world danger probabilities."
                )

            except Exception as error:
                st.error(f"Prediction error: {error}")

# --------------------------------
# FOOTER
# --------------------------------
st.divider()

st.markdown("""
<div class="footer">
    Women Safety Analytics | Academic Machine Learning Project
    <br><br>
    Built with Python • Scikit-learn • NLP • Streamlit
    <br>
    Avoid entering personal or sensitive information.
</div>
""", unsafe_allow_html=True)
