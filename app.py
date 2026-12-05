
import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="Women Safety Analytics",
    page_icon="🛡️",
    layout="centered"
)

# Load model and vectorizer
@st.cache_resource
def load_resources():
    model = joblib.load("models/women_safety_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_resources()
except (FileNotFoundError, EOFError, ModuleNotFoundError) as error:
    st.error("Model files could not be loaded. Please check your models folder.")
    st.stop()

# Application heading
st.title("🛡️ Women Safety Analytics")
st.caption("AI, Machine Learning and NLP Based Text Classification")

# Safety information
st.info(
    "Educational prototype only. This application cannot "
    "determine real-world danger or replace human judgment "
    "or emergency services."
)

# Sidebar
st.sidebar.title("Project Information")
st.sidebar.write("Project: Women Safety Analytics")
st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Feature Extraction: TF-IDF")
st.sidebar.write("Interface: Streamlit")

# Message input
st.subheader("Enter Your Message")

message = st.text_area(
    "Message",
    placeholder="Type an English text message here...",
    max_chars=1000
)

# Analyze button
if st.button("Analyze Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message.")

    elif len(message.strip()) < 3:
        st.warning("Please enter a longer message.")

    else:
        try:
            message_vector = vectorizer.transform([message])

            prediction = model.predict(message_vector)[0]
            probabilities = model.predict_proba(message_vector)[0]

            st.subheader("Classification Result")
            st.success(f"Predicted Category: {prediction}")

            st.subheader("Model Scores")

            for label, score in zip(model.classes_, probabilities):
                st.write(f"{label}: {score:.2%}")
                st.progress(float(score))

            st.caption(
                "Scores represent model confidence across its learned "
                "categories. They are not real-world risk probabilities."
            )

        except Exception:
            st.error("Unable to analyze this message. Please try again.")

st.divider()

st.caption(
    "Privacy note: This demonstration does not intentionally save "
    "messages entered into the text box. Avoid entering personal or "
    "sensitive information."
)
