import requests
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY_APLHADVANTAGE = os.getenv("APHAVANTAGE_API_KEY")
BASE_URL = "https://www.alphavantage.co/query?"

def get_todays_price(ticker: str) -> dict | None:
    """
    Fetch the latest daily time-series data for a given ticker.

    Returns
    -------
    requests.Response
        The raw Response object so callers (and tests) can inspect status,
        headers, JSON, etc.
    """
    try:
        url = f"{BASE_URL}function=TIME_SERIES_DAILY&symbol={ticker}&apikey={API_KEY_APLHADVANTAGE}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Price fetch failed for {ticker}: {e}")
        return None


def get_news_summary(ticker: str) -> dict | None:
    """
    Fetch the latest news summary for a given ticker.

    Returns
    -------
    requests.Response
        The raw Response object so callers (and tests) can inspect status,
        headers, JSON, etc.
    """
    try:
        url = f"{BASE_URL}function=NEWS_SENTIMENT&tickers={ticker}&apikey={API_KEY_APLHADVANTAGE}"  
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"News summary fetch failed for {ticker}: {e}")
        return None