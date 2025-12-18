from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from alpha_vantage import get_todays_price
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
        
        # Process the data into a summary 
        summary = create_full_summary(time_series, ticker)
        return summary
    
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
            
            # Combine formatted summary + LLM takeaway
            final_output = f"{tool_result}\n\n---\n\n### 💡 Takeaway\n> {takeaway}"
            return final_output
        elif tool_result:
            return tool_result
    
    return "Unable to fetch stock data."
