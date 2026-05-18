import streamlit as st
import pickle
import os
from src.preprocess import preprocess_text

# Page configuration for a professional look
st.set_page_config(
    page_title="SMS Message Analysis",
    page_icon="✉️",
    layout="centered"
)

# Custom CSS for a cleaner, more "human" aesthetic
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stTextArea textarea {
        border-radius: 10px;
    }
    .stButton button {
        border-radius: 20px;
        width: 100%;
        background-color: #007bff;
        color: white;
    }
    .result-header {
        font-weight: 600;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    model_path = "models/model.pkl"
    vectorizer_path = "models/vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Application Header
st.title("Message Intelligence")
st.write("""
    This tool helps identify whether a text message is likely to be legitimate or a spam attempt. 
    It uses a statistical model trained on thousands of real-world SMS examples.
""")

# Loading model and vectorizer
model, vectorizer = load_assets()

if model is None or vectorizer is None:
    st.info("The analysis engine is not yet ready. Please run the training script to initialize the model.")
else:
    # Input section
    with st.container():
        message_text = st.text_area(
            "Paste the message you'd like to analyze", 
            placeholder="Enter the text of the SMS here...",
            height=150
        )

        if st.button("Analyze"):
            if not message_text.strip():
                st.info("Please provide some text to analyze.")
            else:
                # Processing
                clean_text = preprocess_text(message_text)
                vectorized_text = vectorizer.transform([clean_text])
                
                # Inference
                prediction = model.predict(vectorized_text)[0]
                confidence = model.predict_proba(vectorized_text)[0]
                
                st.divider()
                
                # Output Presentation
                if prediction == "spam":
                    st.error("This message appears to be spam.")
                    st.write(f"The analysis indicates a high probability ({confidence[1]*100:.1f}%) of this being an unwanted or malicious message.")
                else:
                    st.success("This message looks safe.")
                    st.write(f"Our model is confident ({confidence[0]*100:.1f}%) that this is a regular, legitimate communication.")

# Contextual Information
with st.expander("How this works"):
    st.write("""
        Behind the scenes, we process the text by removing common 'stop' words and reducing words to their base forms (lemmatization). 
        The processed text is then converted into a numerical representation that a Naive Bayes classifier uses to determine the intent of the message.
    """)

st.divider()
st.caption("Powered by Machine Learning | Designed for clarity.")
