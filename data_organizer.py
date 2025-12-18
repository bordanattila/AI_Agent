import pandas as pd
import numpy as np

from alpha_vantage import get_ticker_name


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
        
        # Build the summary string with compact responsive HTML/CSS layout
        summary = f"""
<style>
.stock-header {{ text-align: center; margin-bottom: 1rem; }}
.stock-grid {{ display: grid; grid-template-columns: 1fr; gap: 0.75rem; }}
@media (min-width: 768px) {{ .stock-grid {{ grid-template-columns: 1fr 1fr; }} }}
.card {{ background: rgba(255,255,255,0.03); border-radius: 8px; padding: 0.75rem; border: 1px solid rgba(255,255,255,0.1); }}
.card h4 {{ margin: 0 0 0.5rem 0; font-size: 0.9rem; opacity: 0.8; }}
.metric-row {{ display: flex; justify-content: space-between; padding: 0.25rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); }}
.metric-row:last-child {{ border-bottom: none; }}
.metric-label {{ opacity: 0.7; font-size: 0.85rem; }}
.metric-value {{ font-weight: bold; font-size: 0.85rem; }}
.green {{ color: #00c853; }}
.red {{ color: #ff1744; }}
.blue {{ color: #2196f3; }}
.orange {{ color: #ff9800; }}
.full-width {{ grid-column: 1 / -1; }}
</style>

<div class="stock-header">
<h2>📊 {ticker.upper()} ({get_ticker_name(ticker)})</h2>
<small style="opacity: 0.6;">{start_date} → {end_date} ({num_days} trading days)</small>
</div>

<div class="stock-grid">
<div class="card">
<h4>📅 Last Trading Day</h4>
<div class="metric-row"><span class="metric-label">Open</span><span class="metric-value blue">${last_day_open:.2f}</span></div>
<div class="metric-row"><span class="metric-label">Close</span><span class="metric-value blue">${last_day_close:.2f}</span></div>
<div class="metric-row"><span class="metric-label">Change</span><span class="metric-value {'green' if last_day_change >= 0 else 'red'}">${last_day_change:+.2f} ({last_day_change_pct:+.2f}%)</span></div>
</div>

<div class="card">
<h4>📈 90-Day Performance</h4>
<div class="metric-row"><span class="metric-label">Start</span><span class="metric-value blue">${start_close:.2f}</span></div>
<div class="metric-row"><span class="metric-label">End</span><span class="metric-value blue">${end_close:.2f}</span></div>
<div class="metric-row"><span class="metric-label">Change</span><span class="metric-value {'green' if total_change >= 0 else 'red'}">${total_change:+.2f} ({total_change_pct:+.2f}%)</span></div>
</div>

<div class="card">
<h4>🎯 Period Extremes</h4>
<div class="metric-row"><span class="metric-label green">▲</span><span>High</span><span class="metric-value green">${period_high:.2f} <small style="opacity:0.6;">({high_date})</small></span></div>
<div class="metric-row"><span class="metric-label red">▼</span><span>Low</span><span class="metric-value red">${period_low:.2f} <small style="opacity:0.6;">({low_date})</small></span></div>
</div>

<div class="card">
<h4>📊 Daily Swings</h4>
<div class="metric-row"><span class="metric-label">✅ Best</span><span class="metric-value green">{best_return:+.2f}% <small style="opacity:0.6;">({best_date})</small></span></div>
<div class="metric-row"><span class="metric-label">❌ Worst</span><span class="metric-value red">{worst_return:+.2f}% <small style="opacity:0.6;">({worst_date})</small></span></div>
</div>

<div class="card full-width">
<h4>📉 Volatility</h4>
<div class="metric-row"><span class="metric-label">Daily Std Dev</span><span class="metric-value orange">{volatility:.2f}%</span></div>
<div class="metric-row"><span class="metric-label">Assessment</span><span class="metric-value">{vol_interpretation}</span></div>
</div>
</div>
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
