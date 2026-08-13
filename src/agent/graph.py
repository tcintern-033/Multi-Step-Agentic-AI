import logging
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from src.config import OPENAI_MODEL
from src.agent.state import AgentState
from src.tools.calculator import calculator
from src.tools.rag_tool import search_knowledge_base

logger = logging.getLogger("agent")

# Define tools
tools = [calculator, search_knowledge_base]

llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
llm_with_tools = llm.bind_tools(tools)

# Define nodes
def agent_node(state: AgentState):
    logger.info("[AGENT] Generating response...")
    response = llm_with_tools.invoke(state["messages"])
    
    # Check if a tool was selected
    if response.tool_calls:
        logger.info(f"[AGENT] Tool selected: {response.tool_calls[0]['name']}")
    else:
        logger.info("[AGENT] Final response generated directly.")
        
    return {"messages": [response]}

import os
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# Build the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", agent_node)
tool_node = ToolNode(tools)
workflow.add_node("tools", tool_node)

# Add edges
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)
workflow.add_edge("tools", "agent")

# Configure persistent memory checkpointer
db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "checkpoints.sqlite")
os.makedirs(os.path.dirname(db_path), exist_ok=True)
conn = sqlite3.connect(db_path, check_same_thread=False)
memory = SqliteSaver(conn)
memory.setup() # Ensure tables are created

# Compile graph
graph = workflow.compile(checkpointer=memory)
