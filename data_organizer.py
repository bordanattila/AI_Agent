import pandas as pd
import numpy as np


def create_full_summary(time_series_data: dict, ticker: str, days: int = 90) -> str:
    """
    Process Alpha Vantage time series data and return a formatted summary string.
    
    Parameters
    ----------
    time_series_data : dict
        Raw time series data from Alpha Vantage (date-keyed dictionary)
    ticker : str
        The stock ticker symbol
    days : int
        Number of trading days to analyze (default 90)
    
    Returns
    -------
    str
        Formatted summary string ready for LLM to present
    """
    if not time_series_data:
        return "Error: No data provided"
    
    try:
        # Create DataFrame from the time series
        df = pd.DataFrame.from_dict(time_series_data, orient="index")
        df = df.rename(columns={
            "1. open": "open",
            "2. high": "high",
            "3. low": "low",
            "4. close": "close",
            "5. volume": "volume"
        })
        
        # Convert to numeric and sort by date
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # Take the last N trading days
        df = df.tail(days)
        num_days = len(df)
        
        print(df.head())
        print(df.tail())


        if num_days == 0:
            return "Error: No valid data after processing"
        
        # Calculate daily returns
        df["daily_return"] = df["close"].pct_change() * 100
        
        # Extract key metrics
        start_date = df.index[0].strftime("%Y-%m-%d")
        end_date = df.index[-1].strftime("%Y-%m-%d")
        start_close = df["close"].iloc[0]
        end_close = df["close"].iloc[-1]
        total_change = end_close - start_close
        total_change_pct = (total_change / start_close) * 100
        last_day_open = df["open"].iloc[-1]
        last_day_close = df["close"].iloc[-1]
        last_day_change = last_day_close - last_day_open
        last_day_change_pct = (last_day_change / last_day_open) * 100
        
        # High and low
        high_idx = df["close"].idxmax()
        low_idx = df["close"].idxmin()
        period_high = df["close"].max()
        period_low = df["close"].min()
        high_date = high_idx.strftime("%Y-%m-%d")
        low_date = low_idx.strftime("%Y-%m-%d")
        
        # Best and worst days (skip first day which has NaN return)
        returns_valid = df["daily_return"].dropna()
        if len(returns_valid) > 0:
            best_day_idx = returns_valid.idxmax()
            worst_day_idx = returns_valid.idxmin()
            best_return = returns_valid.max()
            worst_return = returns_valid.min()
            best_date = best_day_idx.strftime("%Y-%m-%d")
            worst_date = worst_day_idx.strftime("%Y-%m-%d")
        else:
            best_return = worst_return = 0
            best_date = worst_date = "N/A"
        
        # Volatility
        volatility = returns_valid.std() if len(returns_valid) > 0 else 0
        
        # Interpret volatility
        if volatility < 1:
            vol_interpretation = "Low volatility, relatively stable"
        elif volatility < 2:
            vol_interpretation = "Moderate volatility, typical for large caps"
        elif volatility < 3:
            vol_interpretation = "Above average volatility"
        else:
            vol_interpretation = "High volatility, significant price swings"
        
        # Determine color for total change (green for positive, red for negative)
        change_color = "#00c853" if total_change >= 0 else "#ff1744"
        last_day_color = "#00c853" if last_day_change >= 0 else "#ff1744"
        
        # Build the summary string with markdown/HTML styling
        summary = f"""
## 📊 {ticker.upper()} — Stock Summary

---

### 📅 Last Trading Day
| Metric | Value |
|--------|-------|
| Open | <span style="color: #2196f3; font-weight: bold;">${last_day_open:.2f}</span> |
| Close | <span style="color: #2196f3; font-weight: bold;">${last_day_close:.2f}</span> |
| Change | <span style="color: {last_day_color}; font-weight: bold;">${last_day_change:+.2f} ({last_day_change_pct:+.2f}%)</span> |

---

### 📈 90-Day Performance
**Period:** `{start_date}` → `{end_date}` ({num_days} trading days)

| Metric | Value |
|--------|-------|
| Start Close | <span style="color: #2196f3; font-weight: bold;">${start_close:.2f}</span> |
| End Close | <span style="color: #2196f3; font-weight: bold;">${end_close:.2f}</span> |
| Total Change | <span style="color: {change_color}; font-weight: bold;">${total_change:+.2f} ({total_change_pct:+.2f}%)</span> |

---

### 🎯 Period Extremes
| | Price | Date |
|--|-------|------|
| 🔺 Highest | <span style="color: #00c853; font-weight: bold;">${period_high:.2f}</span> | {high_date} |
| 🔻 Lowest | <span style="color: #ff1744; font-weight: bold;">${period_low:.2f}</span> | {low_date} |

---

### 📊 Daily Performance
| | Return | Date |
|--|--------|------|
| ✅ Best Day | <span style="color: #00c853; font-weight: bold;">{best_return:+.2f}%</span> | {best_date} |
| ❌ Worst Day | <span style="color: #ff1744; font-weight: bold;">{worst_return:+.2f}%</span> | {worst_date} |

---

### 📉 Volatility
- **Daily Std Dev:** <span style="color: #ff9800; font-weight: bold;">{volatility:.2f}%</span>
- **Assessment:** {vol_interpretation}
"""
        return summary.strip()
    
    except Exception as e:
        return f"Error processing data: {str(e)}"


def data_organizer(data: dict) -> dict:
    """
    Legacy function - organize Alpha Vantage price data into a summary dict.
    Kept for backwards compatibility.
    """
    if not data:
        return {"error": "No data provided"}
    
    try:
        df = (pd.DataFrame.from_dict(data, orient="index")
              .rename(columns={
                  "1. open": "open",
                  "2. high": "high",
                  "3. low": "low",
                  "4. close": "close",
              })
              .astype(float)
              .sort_index()
        )
        
        df["return"] = df["close"].pct_change()
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else None
        
        summary = {
            "latest_date": df.index[-1],
            "latest_close": float(latest["close"]),
            "day_range": (float(latest["low"]), float(latest["high"])),
            "day_change": float(latest["close"] - prev["close"]) if prev is not None else None,
            "day_change_pct": float((latest["close"] / prev["close"] - 1) * 100) if prev is not None else None,
        }
        return summary
    
    except Exception as e:
        return {"error": str(e)}
