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
    task='text-generation',
)
llm = ChatHuggingFace(llm=myllm)

# ------------------ TOOLS ------------------
API_KEY = "JFWPH1ZRTNQH5EFG"
BASE_URL = "https://www.alphavantage.co/query"

def get_stock_price(symbol: str):
    """Fetch latest stock price from Alpha Vantage"""
    print(f"[DEBUG] Tool used: get_stock_price for symbol {symbol}")
    params = {"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": API_KEY}
    response = requests.get(BASE_URL, params=params)
    result = response.json()
    print(f"[DEBUG] get_stock_price returned: {result}")
    return result

def buy_stock(symbol: str, quantity: int):
    """
    Use this tool to buy stocks. It triggers an interrupt for human approval.
    """
    print(f"[DEBUG] Tool used: buy_stock for {quantity} shares of {symbol}")
    approved = interrupt(f"Do you approve buying {quantity} shares of {symbol}? (yes/no)")
    print(f"[DEBUG] Interrupt triggered, waiting for human response...")
    
    if isinstance(approved, str) and approved.lower() == "yes":
        result = {"status": "success", "message": f"Purchased {quantity} shares of {symbol}"}
    else:
        result = {"status": "cancelled", "message": f"Purchase of {quantity} shares of {symbol} was declined"}
    
    print(f"[DEBUG] buy_stock returned: {result}")
    return result

# Bind tools to LLM
llm = llm.bind_tools([buy_stock, get_stock_price])
tools = ToolNode([buy_stock, get_stock_price])

# ------------------ STATE & WORKFLOW ------------------
class Mystate(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage | ToolMessage], add_messages]

def ask_model(state: Mystate) -> Mystate:
    print(f"[DEBUG] Node executing: ask_model")
    
    # Simply forward the messages without forcing a tool call
    messages = state["messages"].copy()
    
    llm_msg = llm.invoke(messages)
    print(f"[DEBUG] ask_model returned: {llm_msg}")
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
config = {"configurable": {"thread_id": "3"}}
workflow = graph.compile(checkpointer=checkpointer)

# ------------------ MAIN TERMINAL LOOP ------------------
while True:
    user_msg = input("Ask model: ")
    if user_msg.lower() == "exit":
        break

    # Wrap user message for workflow
    state_input = {"messages": [HumanMessage(content=user_msg)]}
    print(f"[DEBUG] New user message: {user_msg}")
    
    # Send user input to workflow
    result = workflow.invoke(state_input, config=config)
    
    # Resume loop for human input if interrupt occurs
    while "__interrupt__" in result:
        intr_msg = result["__interrupt__"][0].value
        print("\n--- Human approval required ---")
        print(intr_msg)
        
        user_input = input("Type yes or no: ")
        result = workflow.invoke(
            Command(resume=user_input.strip()),  # official usage
            config=config
        )

    # Print only AI messages
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print(msg.content)
