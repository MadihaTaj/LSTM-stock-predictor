#this is the file that holds our main code
import streamlit as st
import joblib
import numpy as np
from tensorflow.keras.models import load_model

st.write("Hello, welcome to my Streamlit app! lets try predict stocks")
#load the LSTM model and scaler
model = load_model("LSTM_model.keras")
scaler = joblib.load("LSTM_scaler.pkl")

# take the input from the user
prices = st.text_input("Enter the stock data (comma-seperated):") 

if st.button("Predict"):
    # convert the input string to a numpy array
    prices = np.array([float(x) for x in prices.split(",")]).reshape(-1, 1)
    
    # scale the input data
    prices_scaled = scaler.transform(prices)
    
    # reshape the data for LSTM model
    prices_scaled = prices_scaled.reshape((1, prices_scaled.shape[0], 1))
    
    # make prediction
    prediction_scaled = model.predict(prices_scaled)
    
    # inverse transform the prediction to get the actual stock price
    prediction = scaler.inverse_transform(prediction_scaled)
    
    st.write(f"The predicted stock price is: {prediction[0][0]}")