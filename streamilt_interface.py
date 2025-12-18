import streamlit as st
from llm import run_agent

st.set_page_config(page_title="Stock Price Tracker", page_icon="📈", layout="wide")

# Add custom CSS for max-width container
st.markdown("""
<style>
    .block-container { max-width: 900px; margin: auto; padding-top: 2rem; }
    [data-testid="stTextInput"] { max-width: 400px; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Stock Price Tracker")
st.write("Enter a ticker symbol and the AI will analyze its performance. It will also provide a news summary of the stock.")

ticker = st.text_input("Enter a ticker symbol (e.g., AAPL, MSFT, GOOGL)")

if ticker:
    with st.spinner(f"Analyzing {ticker.upper()}..."):
        try:
            result = run_agent(ticker)
            st.markdown(result, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error analyzing {ticker}: {e}")
else:
    st.info("Please enter a ticker symbol to get started.")
