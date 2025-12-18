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

news_analysis_prompt = """
You are a financial news analyst. Analyze the following news articles about {ticker} and provide a concise summary.

RULES:
- Write 5-6 sentences summarizing the key themes across all articles
- Then provide your overall sentiment assessment (Bullish/Bearish/Neutral) with a 1-sentence explanation
- Be objective and factual
- Do NOT give investment advice
- Do NOT invent information not in the articles

NEWS ARTICLES:
{news_data}

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
**Summary:** [Your 5-6 sentence summary here]

**Overall Sentiment:** [Bullish/Bearish/Neutral] - [1 sentence explanation]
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

# Define the news summary tool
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


def format_news_for_llm(raw_data: dict) -> str:
    """Format raw news API data into a string for LLM analysis."""
    feed = raw_data.get("feed", [])
    if not feed:
        return ""
    
    articles = feed[:5]
    news_text = []
    
    for i, article in enumerate(articles, 1):
        title = article.get("title", "No title")
        source = article.get("source", "Unknown")
        summary = article.get("summary", "")
        time_published = article.get("time_published", "")
        
        if time_published:
            try:
                date_part = time_published[:8]
                formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
            except:
                formatted_date = ""
        else:
            formatted_date = ""
        
        news_text.append(f"Article {i}: {title}\nSource: {source} | Date: {formatted_date}\n{summary}\n")
    
    return "\n".join(news_text)


def format_news_display(raw_data: dict, ticker: str, llm_analysis: str) -> str:
    """Format news section for display with LLM analysis at top."""
    feed = raw_data.get("feed", [])
    
    if not feed:
        return f"## 📰 News for {ticker.upper()}\n\nNo recent news articles found."
    
    articles = feed[:5]
    
    # Start with LLM analysis
    output_lines = [f"## 📰 News Analysis for {ticker.upper()}\n"]
    output_lines.append(llm_analysis)
    output_lines.append("\n---\n")
    output_lines.append("### 📋 Recent Headlines\n")
    
    for i, article in enumerate(articles, 1):
        title = article.get("title", "No title")
        source = article.get("source", "Unknown source")
        url = article.get("url", "#")
        time_published = article.get("time_published", "")
        
        if time_published:
            try:
                date_part = time_published[:8]
                formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
            except:
                formatted_date = time_published
        else:
            formatted_date = "Unknown date"
        
        output_lines.append(f"**{i}. {title}**")
        output_lines.append(f"<small>{source} • {formatted_date} • [Link]({url})</small>\n")
    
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
            return None, "Error: Could not fetch news summary for this ticker."
        
        # Return raw data for LLM processing
        return raw_data, ticker
        
    return None


def generate_takeaway(stock_data: str) -> str:
    """Have the LLM generate a one-line takeaway based on the stock data."""
    prompt = takeaway_prompt.format(data=stock_data)
    response = chat.invoke([{"role": "user", "content": prompt}])
    return response.content.strip()


def generate_news_analysis(ticker: str, news_data: str) -> str:
    """Have the LLM analyze news articles and provide summary + sentiment."""
    if not news_data:
        return "**Summary:** No recent news articles available for analysis.\n\n**Overall Sentiment:** Neutral - Insufficient data to assess sentiment."
    
    prompt = news_analysis_prompt.format(ticker=ticker.upper(), news_data=news_data)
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
            # Escape $ signs to prevent Streamlit LaTeX interpretation
            takeaway = takeaway.replace("$", "\\$")
            print("LLM Takeaway:", takeaway)

            # Fetch news data
            news_result = execute_tool("news_summary", tool_args)
            
            # Build final output
            final_output = f"{tool_result}\n\n---\n\n### 💡 Takeaway\n> {takeaway}"
            
            # Add news if available (may fail due to rate limit with free API key)
            if news_result and news_result[0] is not None:
                raw_news_data, news_ticker = news_result
                
                # Have LLM analyze the news
                news_for_llm = format_news_for_llm(raw_news_data)
                llm_analysis = generate_news_analysis(news_ticker, news_for_llm)
                llm_analysis = llm_analysis.replace("$", "\\$")
                print("LLM News Analysis:", llm_analysis)
                
                # Format the final news display
                news_display = format_news_display(raw_news_data, news_ticker, llm_analysis)
                news_display = news_display.replace("$", "\\$")
                
                final_output += f"\n\n---\n\n{news_display}"
            else:
                final_output += "\n\n---\n\n### 📰 News\n> ⚠️ News unavailable (API rate limit reached). Try again later."
            
            return final_output
        elif tool_result:
            return tool_result
    
    return "Unable to fetch stock data."
