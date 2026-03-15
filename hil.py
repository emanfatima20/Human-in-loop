# # hil.py
# from langgraph.prebuilt import ToolNode
# from langgraph.graph import START, END, StateGraph
# from typing import TypedDict, List, Annotated
# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
# from langgraph.graph.message import add_messages
# from langgraph.checkpoint.memory import InMemorySaver
# from langgraph.prebuilt import tools_condition
# from dotenv import load_dotenv
# import requests
# from langchain.tools import tool
# import json

# load_dotenv()

# # ------------------ LLM SETUP ------------------
# myllm = HuggingFaceEndpoint(
#     model='meta-llama/Llama-3.1-8B-Instruct',
#     task='text-generation'
# )
# llm = ChatHuggingFace(llm=myllm)

# # ------------------ TOOLS ------------------
# API_KEY = "JFWPH1ZRTNQH5EFG"
# BASE_URL = "https://www.alphavantage.co/query"

# @tool
# def get_stock_price(symbol: str):
#     """
#     Fetch the latest stock price for a given company symbol.

#     Args:
#         symbol (str): The stock ticker symbol (e.g., "AAPL" for Apple, "TSLA" for Tesla).

#     Returns:
#         dict: Latest stock price info from Alpha Vantage API.
#     """
#     params = {
#         "function": "GLOBAL_QUOTE",
#         "symbol": symbol,
#         "apikey": API_KEY
#     }
#     response = requests.get(BASE_URL, params=params)
#     return response.json()


# @tool
# def buy_stock(symbol: str, quantity: int) -> dict:
#     """
#     Simulate a stock purchase that requires human approval.

#     Args:
#         symbol (str): The stock symbol to buy.
#         quantity (int): Number of shares to buy.

#     Returns:
#         dict: Dict containing "requires_approval" status to trigger human-in-loop.
#     """
#     return {
#         "status": "requires_approval",
#         "message": f"Approve buying {quantity} shares of {symbol}?",
#         "symbol": symbol,
#         "quantity": quantity
#     }

# # Bind tools to LLM
# llm = llm.bind_tools([buy_stock, get_stock_price])
# tools = ToolNode([buy_stock, get_stock_price])

# # ------------------ STATE & WORKFLOW ------------------
# class Mystate(TypedDict):
#     messages: Annotated[List[HumanMessage | AIMessage | ToolMessage], add_messages]

# def ask_model(state: Mystate) -> Mystate:
#     llm_msg = llm.invoke(state["messages"])
#     return {"messages": [llm_msg]}

# graph = StateGraph(Mystate)
# graph.add_node('ask_model', ask_model)
# graph.add_node('tools', tools)
# graph.add_edge(START, 'ask_model')
# graph.add_conditional_edges('ask_model', tools_condition)
# graph.add_edge('tools', 'ask_model')
# graph.add_edge('ask_model', END)

# # ------------------ PERSISTENT CHECKPOINTER ------------------
# checkpointer = InMemorySaver()
# config = {'configurable': {'thread_id': '1'}}

# workflow = graph.compile(checkpointer=checkpointer)

# # ------------------ MAIN TERMINAL LOOP ------------------
# while True:
#     user_msg = input("Ask model: ")
#     if user_msg.lower() == "exit":
#         break

#     result = workflow.invoke({"messages": [HumanMessage(content=user_msg)]}, config=config)

#     for msg in result["messages"]:
#         if isinstance(msg, AIMessage):
#             # Check for function/tool call in content
#             try:
#                 func_call = json.loads(msg.content)
#                 func_name = func_call.get("name")
#                 args = func_call.get("arguments", {})
#             except json.JSONDecodeError:
#                 func_call = None

#             if func_call:
#                 if func_name == "get_stock_price":
#                     tool_output = get_stock_price(**args)
#                     print(f"Stock Price: {tool_output}")
#                 elif func_name == "buy_stock":
#                     user_approval = input(f"Do you want to buy {args['quantity']} of {args['symbol']}? (yes/no): ")
#                     if user_approval.lower() == "yes":
#                         tool_output = {"status": "success", "message": f"Purchased {args['quantity']} shares of {args['symbol']}"}
#                     else:
#                         tool_output = {"status": "cancelled", "message": f"Purchase of {args['quantity']} shares of {args['symbol']} declined"}
#                     print(tool_output)
#             else:
#                 print(msg.content)
# hil_interrupt_fixed.py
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
