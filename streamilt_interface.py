import streamlit as st
from llm import run_agent

st.title("Stock Price Tracker")
st.write("Enter a ticker symbol and the AI will analyze its performance.")

ticker = st.text_input("Enter a ticker symbol (e.g., AAPL, MSFT, GOOGL)")

if ticker:
    with st.spinner(f"Analyzing {ticker}..."):
        try:
            result = run_agent(ticker)
            st.subheader(f"Analysis for {ticker}")
            st.write(result)
        except Exception as e:
            st.error(f"Error analyzing {ticker}: {e}")
else:
    st.info("Please enter a ticker symbol to get started.")
