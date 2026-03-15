from langgraph.prebuilt import ToolNode
from langgraph.graph import START, END, StateGraph
from typing import TypedDict, List, Annotated
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import tools_condition
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
import requests
import json

load_dotenv()

# ------------------ LLM SETUP ------------------
myllm = HuggingFaceEndpoint(
    model='meta-llama/Llama-3.1-8B-Instruct',
    task='text-generation'
)
llm = ChatHuggingFace(llm=myllm)

# ------------------ TOOLS ------------------
API_KEY = "JFWPH1ZRTNQH5EFG"
BASE_URL = "https://www.alphavantage.co/query"

def get_stock_price(symbol: str):
    """Fetch latest stock price from Alpha Vantage"""
    params = {"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": API_KEY}
    response = requests.get(BASE_URL, params=params)
    return response.json()

from langgraph.types import interrupt, Command

def buy_stock(symbol: str, quantity: int):
    """
   Use this tool to but stocks for user and it executes the interrupt function and ask for human 
    """
    # Ask for approval from human
    approved = interrupt(f"Do you approve buying {quantity} shares of {symbol}? (yes/no)")
    
    # When resumed with Command(resume={…}),
    # interrupt(...) will return the resume value here:
    if isinstance(approved, str) and approved.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchased {quantity} shares of {symbol}"
        }
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined"
        }


# Bind tools to LLM
llm = llm.bind_tools([buy_stock, get_stock_price])
tools = ToolNode([buy_stock, get_stock_price])

# ------------------ STATE & WORKFLOW ------------------
class Mystate(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage | ToolMessage], add_messages]

def ask_model(state: Mystate) -> Mystate:
    llm_msg = llm.invoke(state["messages"])
    
    # Check if the content contains a JSON tool call
    if isinstance(llm_msg.content, str) and llm_msg.content.strip().startswith("{"):
        try:
            # Try to parse the content as JSON
            content_json = json.loads(llm_msg.content.strip())
            
            # Check if it's a tool call structure
            if isinstance(content_json, dict) and "name" in content_json and "arguments" in content_json:
                # Create a proper tool call object
                from langchain_core.messages import ToolCall
                
                tool_call = ToolCall(
                    name=content_json["name"],
                    args=content_json["arguments"],
                    id="tool_call_" + str(hash(str(content_json)))
                )
                
                # Replace the message with one containing tool_calls
                llm_msg = AIMessage(
                    content="",
                    tool_calls=[tool_call]
                )
        except json.JSONDecodeError:
            # Not valid JSON, keep original message
            pass
    
    return {"messages": [llm_msg]}

graph = StateGraph(Mystate)
graph.add_node("ask_model", ask_model)
graph.add_node("tools", tools)
graph.add_edge(START, "ask_model")
graph.add_conditional_edges("ask_model", tools_condition)
graph.add_edge("tools", "ask_model")
graph.add_edge("ask_model", END)

# ------------------ PERSISTENT CHECKPOINTER ------------------
checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "2"}}
workflow = graph.compile(checkpointer=checkpointer)

# ------------------ MAIN TERMINAL LOOP ------------------
while True:
    user_msg = input("Ask model: ")
    if user_msg.lower() == "exit":
        break

    # Send user input to workflow
    result = workflow.invoke({"messages": [HumanMessage(content=user_msg)]}, config=config)
    
    # Resume loop for human input
    while "__interrupt__" in result:
        intr_msg = result["__interrupt__"][0].value
        print("\n--- Human approval required ---")
        print(intr_msg)

        # Ask human for approval
        user_input = input("Type yes or no: ")

        # Pass human input via Command(resume=…)
        result = workflow.invoke(
            Command(resume=user_input.strip()),  # official usage
            config=config
        )

    # Print AI messages
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print(msg.content)