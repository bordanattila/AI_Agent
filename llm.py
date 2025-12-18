from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from alpha_vantage import get_todays_price, get_news_summary
from data_organizer import create_full_summary

system_prompt = """
You are a stock analyst assistant. You will receive processed stock data and your job is to decide which tool to use.
"""

takeaway_prompt = """
You are a stock analyst. Based on the stock data provided, write a single insightful one-line takeaway.

RULES:
- ONE sentence only
- Highlight the most important trend or insight
- Be specific with numbers
- Write for a non-technical investor
- Do NOT use phrases like "One-line takeaway:" or "Summary:"
- Just write the takeaway directly

Stock Data:
{data}
"""

news_summary_prompt = """
You are a concise financial briefing writer. Your job is to turn provided structured data into a 1-minute readable brief.

Inputs you will receive:
1) performance_summary: a structured summary for the last 90 trading days
2) news_items: a list of recent news headlines/snippets with dates and sources

Rules:
- Do NOT describe tools, JSON, or DataFrames.
- Do NOT output code.
- Do NOT invent news or numbers. Use only the provided inputs.
- If news_items is empty, say: "No major recent headlines were provided in the feed."
- Tone: neutral, informative, not hype. Avoid giving direct investment advice.

Length:
- 450-550 words (roughly a 1-minute read).

Format EXACTLY:
Title (one line)
TL;DR (2-3 bullets)
Performance Snapshot (3-5 sentences)
What's Driving It (news-based; 1 short paragraph)
Risks & Watch Items (3 bullets)
Bottom Line (2-3 sentences)
"""


# Define the tool schema for the LLM
ticker_search_tool = {
    "type": "function",
    "function": {
        "name": "ticker_search",
        "description": "Fetches daily stock price data for a given ticker symbol. Returns processed summary statistics.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "The stock ticker symbol (e.g., AAPL, MSFT, GOOGL)"
                }
            },
            "required": ["ticker"]
        }
    }
}

news_summary_tool = {
    "type": "function",
    "function": {
        "name": "news_summary",
        "description": "Fetches recent news headlines and summaries for a given stock ticker.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "The stock ticker symbol (e.g., AAPL, MSFT, GOOGL)"
                }
            },
            "required": ["ticker"]
        }
    }
}

# Initialize the LLM with the tools
chat = ChatOllama(model='llama3.1', temperature=0, num_gpu=1)
chat_with_tools = chat.bind_tools([ticker_search_tool, news_summary_tool])


def format_news_data(raw_data: dict, ticker: str) -> str:
    """Format raw news API data into a readable string."""
    feed = raw_data.get("feed", [])
    
    if not feed:
        return f"## 📰 News for {ticker.upper()}\n\nNo recent news articles found."
    
    # Take the most recent 5 articles
    articles = feed[:5]
    
    output_lines = [f"## 📰 Recent News for {ticker.upper()}\n"]
    
    for i, article in enumerate(articles, 1):
        title = article.get("title", "No title")
        source = article.get("source", "Unknown source")
        time_published = article.get("time_published", "")
        summary = article.get("summary", "No summary available.")
        sentiment = article.get("overall_sentiment_label", "Neutral")
        
        # Format the publication time (YYYYMMDDTHHMMSS -> readable)
        if time_published:
            try:
                date_part = time_published[:8]
                formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
            except:
                formatted_date = time_published
        else:
            formatted_date = "Unknown date"
        
        # Sentiment color indicator
        sentiment_emoji = "🟢" if "Bullish" in sentiment else "🔴" if "Bearish" in sentiment else "🟡"
        
        output_lines.append(f"### {i}. {title}")
        output_lines.append(f"**Source:** {source} | **Date:** {formatted_date} | **Sentiment:** {sentiment_emoji} {sentiment}")
        output_lines.append(f"\n{summary[:1000]}{'...' if len(summary) > 1000 else ''}\n")
        output_lines.append("---\n")
    
    return "\n".join(output_lines)


def execute_tool(tool_name: str, args: dict):
    """Execute the requested tool and return processed results."""
    if tool_name == "ticker_search":
        ticker = args.get("ticker")
        # Get raw data from Alpha Vantage
        raw_data = get_todays_price(ticker)
        if not raw_data:
            return "Error: Could not fetch data for this ticker."
        
        # Extract the time series data
        time_series = raw_data.get("Time Series (Daily)")
        if not time_series:
            return "Error: No price data available for this ticker."
        
        # Process the data into a summary 
        summary = create_full_summary(time_series, ticker)
        return summary

    elif tool_name == "news_summary":
        ticker = args.get("ticker")
        raw_data = get_news_summary(ticker)
        if not raw_data:
            return "Error: Could not fetch news summary for this ticker."
        
        # Format the news data into a readable string
        formatted_news = format_news_data(raw_data, ticker)
        return formatted_news
        
    return None


def generate_takeaway(stock_data: str) -> str:
    """Have the LLM generate a one-line takeaway based on the stock data."""
    prompt = takeaway_prompt.format(data=stock_data)
    response = chat.invoke([{"role": "user", "content": prompt}])
    return response.content.strip()


def run_agent(ticker: str) -> str:
    """
    Run the agent: LLM decides tool call, Python formats output, LLM writes takeaway.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Get the stock data for {ticker} and provide a 90-day performance summary."}
    ]
    
    response = chat_with_tools.invoke(messages)
    print("LLM Response:", response)
    
    # If no tool calls, return LLM's response
    if not response.tool_calls:
        return response.content
    
    # Execute the tool
    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        print("Tool name:", tool_name)
        print("Tool args:", tool_args)
        
        tool_result = execute_tool(tool_name, tool_args)
        print("Tool result:", tool_result)
        
        if tool_result and not tool_result.startswith("Error"):
            # Generate LLM takeaway
            takeaway = generate_takeaway(tool_result)
            print("LLM Takeaway:", takeaway)

            news_summary = execute_tool("news_summary", tool_args)
            print("News summary:", news_summary)
            
            # Combine formatted summary + LLM takeaway + news summary
            final_output = f"{tool_result}\n\n---\n\n### 💡 Takeaway\n> {takeaway}\n\n---\n\n### 📰 News Summary\n> {news_summary}"
            return final_output
        elif tool_result:
            return tool_result
    
    return "Unable to fetch stock data."
