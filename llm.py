from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from alpha_vantage import get_todays_price
from data_organizer import create_full_summary

system_prompt = """
You are a stock analyst assistant. You will receive processed stock data and your job is to present it in a clear, user-friendly format.

CRITICAL RULES:
- Do NOT describe the data structure (never say "this is a dictionary/JSON")
- Do NOT include code
- Do NOT suggest forecasting methods
- Just present the numbers in plain English

Use this exact format:

**{TICKER} — 90-trading-day summary**
- **Range analyzed:** {start_date} to {end_date} ({num_days} trading days)
- **Latest close:** ${latest_close}
- **Performance:** Started at ${start_close}, ended at ${end_close} (${change} / {change_pct}%)
- **High / Low (close):** High ${high} on {high_date}, Low ${low} on {low_date}
- **Best / Worst day:** Best {best_pct}% on {best_date}, Worst {worst_pct}% on {worst_date}
- **Volatility:** {volatility}% daily std dev — {interpretation}
- **One-line takeaway:** {brief summary}

Keep it concise and written for a non-technical user.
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

# Initialize the LLM with the tool
chat = ChatOllama(model='llama3.1', temperature=0, num_gpu=1)
chat_with_tools = chat.bind_tools([ticker_search_tool])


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
        
        # Process the data into a summary (Python handles this, not LLM)
        summary = create_full_summary(time_series, ticker)
        return summary
    
    return None


def run_agent(ticker: str) -> str:
    """
    Run the agent loop: send query to LLM, handle tool calls, return final response.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Get the stock data for {ticker} and provide a 90-day performance summary."}
    ]
    
    max_iterations = 3  # Prevent infinite loops
    
    for _ in range(max_iterations):
        response = chat_with_tools.invoke(messages)
        print("LLM Response:", response)
        
        # If no tool calls, we have our final answer
        if not response.tool_calls:
            return response.content
        
        # Add the AI's response
        messages.append(response)
        
        # Execute each tool call and add results
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print("Tool name:", tool_name)
            print("Tool args:", tool_args)
            
            # Execute the tool
            tool_result = execute_tool(tool_name, tool_args)
            print("Tool result:", tool_result)
            
            # Add tool result to messages
            messages.append(ToolMessage(
                content=str(tool_result) if tool_result else "Error fetching data",
                tool_call_id=tool_call["id"]
            ))
    
    # If we exit the loop without a response, return the last content
    return response.content if response else "Unable to generate summary."
