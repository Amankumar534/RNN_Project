import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


model = load_model('model_final.h5')

with open('tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)


st.title("Twitter Tweets Sentiment Analysis")

tweet = st.text_area("Enter the Tweet:")

if st.button("Predict Sentiment") and tweet.strip():
    sequence = tokenizer.texts_to_sequences([tweet])
    padded_sequence = pad_sequences(sequence, padding='post', maxlen=166)

    # Make prediction
    prediction = model.predict(padded_sequence)
    predict_class = np.argmax(prediction, axis=1)[0]

    sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

    st.write(f"Predicted sentiment: {sentiment_map[predict_class]}")