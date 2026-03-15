from langgraph.prebuilt import ToolNode
from langgraph.graph import START, END # Nodes, edges, and graph structure
from typing import TypedDict  # For typed dictionaries
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # AI, Human, Tool messages
from langgraph.graph.message import add_messages

from dotenv import load_dotenv
from langgraph.types import interrupt, Command

from typing import TypedDict, Annotated

load_dotenv()

llm=HuggingFaceEndpoint(
    model='meta-llama/Llama-3.1-8B-Instruct',
    task='text-generation'
)

model=ChatHuggingFace(llm=llm)

class StateGraph(TypedDict):
    messages: Annotated[list[HumanMessage | AIMessage], add_messages]  

def chat_node(state:StateGraph)->StateGraph:
    
     query=state['messages'][-1].content
     output=model.invoke(query)
     ai_msg = AIMessage(content=output)

    # Use add_messages reducer to update state
     state = add_messages(state, [ai_msg])

     return state
