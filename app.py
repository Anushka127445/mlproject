import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#  Load model and preprocessing tools

model = joblib.load("mental_health_model.pkl")      # trained model file
vectorizer = joblib.load("vectorizer.pkl")          # TF-IDF vectorizer
le = joblib.load("label_encoder.pkl")               # LabelEncoder for classes


# Streamlit page configuration

st.set_page_config(
    page_title="Mental Health Text Classifier",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Mental Health Sentiment Analyzer")
st.markdown("Analyze your mental health based on text input using an AI model.")

#  Sidebar information

with st.sidebar:
    st.header("📘 About the Project")
    st.write("""
    This app uses **XGBoost Classifier** to detect the emotional or mental
    condition expressed in text messages.
    It classifies text into one of the following categories:
    - Normal  
    - Stress  
    - Anxiety  
    - Depression  
    - Bipolar  
    - Suicidal  
    - Personality Disorder
    """)
    st.info("Developed by **Anushka Rathore & Isha Rathore**")


# Input section

st.subheader("💬 Enter a statement to analyze:")
user_input = st.text_area("Type your text here...", height=120)

if st.button("🔍 Analyze Text"):
    if user_input.strip() == "":
        st.warning("Please enter some text before analyzing.")
    else:
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)
        label = le.inverse_transform(prediction)[0]

        # Confidence score
        proba = model.predict_proba(input_vec)
        confidence = proba.max() * 100

        # Display output with emoji indicator
        st.subheader("🧩 Prediction Result:")
        if label == "Depression":
            st.error(f"😔 Detected Mental State: **{label}**")
        elif label == "Anxiety":
            st.warning(f"😟 Detected Mental State: **{label}**")
        elif label == "Stress":
            st.warning(f"😫 Detected Mental State: **{label}**")
        elif label == "Bipolar":
            st.info(f"⚖️ Detected Mental State: **{label}**")
        elif label == "Suicidal":
            st.error(f"🚨 Detected Mental State: **{label}**")
        elif label == "Personality disorder":
            st.info(f"🧬 Detected Mental State: **{label}**")
        else:
            st.success(f"😊 You seem to be **{label}**")

        st.caption(f"📊 Model Confidence: **{confidence:.2f}%**")

        # Plot probability chart
        st.subheader("📈 Model Confidence for Each Class:")
        probs = proba[0]
        classes = le.inverse_transform(np.arange(len(probs)))

        fig, ax = plt.subplots()
        ax.barh(classes, probs, color='skyblue')
        ax.set_xlabel("Probability")
        ax.set_ylabel("Mental State")
        ax.set_title("Prediction Confidence by Class")
        st.pyplot(fig)


# CSV upload for multiple text predictions
st.subheader("📁 Analyze Multiple Texts (CSV Upload)")
uploaded_file = st.file_uploader("Upload a CSV file with a column named 'text'")

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns:
            st.error("❌ CSV must have a column named 'text'")
        else:
            X_vec = vectorizer.transform(df["text"])
            preds = model.predict(X_vec)
            df["Predicted_Label"] = le.inverse_transform(preds)
            st.success("✅ Predictions complete!")
            st.write(df[["text", "Predicted_Label"]])

            # Download option
            csv_output = df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Results as CSV", csv_output, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Error reading file: {e}")
