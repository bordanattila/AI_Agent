import requests
from dotenv import load_dotenv
import os
import time

load_dotenv()
API_KEY_APLHADVANTAGE = os.getenv("APHAVANTAGE_API_KEY")
BASE_URL = "https://www.alphavantage.co/query?"

# Track last API call time for rate limiting
_last_api_call = 0


def _check_rate_limit(data: dict) -> bool:
    """Check if response indicates rate limiting. Returns True if rate limited."""
    if isinstance(data, dict) and "Information" in data:
        print(f"⚠️ Rate limit hit: {data['Information']}")
        return True
    return False


def _rate_limit_delay():
    """Ensure at least 1.2 seconds between API calls."""
    global _last_api_call
    elapsed = time.time() - _last_api_call
    if elapsed < 1.2:
        time.sleep(1.2 - elapsed)
    _last_api_call = time.time()


def get_todays_price(ticker: str) -> dict | None:
    """
    Fetch the latest daily time-series data for a given ticker.

    Returns
    -------
    dict | None
        The JSON response data, or None if failed/rate limited.
    """
    try:
        _rate_limit_delay()
        url = f"{BASE_URL}function=TIME_SERIES_DAILY&symbol={ticker}&apikey={API_KEY_APLHADVANTAGE}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if _check_rate_limit(data):
            return None
        return data
    except requests.exceptions.RequestException as e:
        print(f"Price fetch failed for {ticker}: {e}")
        return None


def get_news_summary(ticker: str) -> dict | None:
    """
    Fetch the latest news summary for a given ticker.

    Returns
    -------
    dict | None
        The JSON response data, or None if failed/rate limited.
    """
    try:
        _rate_limit_delay()
        url = f"{BASE_URL}function=NEWS_SENTIMENT&tickers={ticker}&apikey={API_KEY_APLHADVANTAGE}"  
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if _check_rate_limit(data):
            return None
        return data
    except requests.exceptions.RequestException as e:
        print(f"News summary fetch failed for {ticker}: {e}")
        return None


def get_ticker_name(ticker: str) -> str | None:
    """
    Fetch the name of a given ticker.

    Returns
    -------
    dict | None
        The JSON response data, or None if failed/rate limited.
    """
    try:
        _rate_limit_delay()
        url = f"{BASE_URL}function=SYMBOL_SEARCH&keywords={ticker.lower()}&apikey={API_KEY_APLHADVANTAGE}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if _check_rate_limit(data):
            return None
        return data['bestMatches'][0]['2. name']
    except requests.exceptions.RequestException as e:
        print(f"Ticker name fetch failed for {ticker}: {e}")
        return None