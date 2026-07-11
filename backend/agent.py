"""
RAG Q&A Agent — answers questions grounded in ingested documents.

Same LangGraph pattern as before (agent node <-> tools node), but this
time the tool is `search_documents`, which queries a Chroma vector store
instead of the filesystem.
"""

import os
from typing import Annotated, AsyncGenerator

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import TypedDict

from ingest import get_vector_store

load_dotenv()

llm = ChatOpenAI(
    model="gpt-oss:20b-cloud",
    api_key=os.getenv("OLLAMA_API_KEY"),
    base_url="http://localhost:11434/v1",
)


@tool
def search_documents(query: str) -> str:
    """Search the ingested document knowledge base for content relevant to
    the query. Returns the top matching chunks along with their source
    filenames, so you can cite them in your answer."""
    vector_store = get_vector_store()
    # k=4: return the 4 most relevant chunks. Higher k = more context but
    # more noise and higher token cost. Tune based on your documents.
    results = vector_store.similarity_search(query, k=4)

    if not results:
        return "No relevant documents found. The knowledge base may be empty — has anything been ingested yet?"

    formatted = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        location = f"{source}" + (f" (page {page + 1})" if page is not None else "")
        formatted.append(f"[Chunk {i} — source: {location}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


TOOLS = [search_documents]
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using a
knowledge base of ingested documents. Always call search_documents to find
relevant information before answering factual questions — never rely on
your own assumptions for anything document-specific. When you answer, cite
which source file(s) your information came from. If the documents don't
contain the answer, say so clearly rather than guessing."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def call_model(state: AgentState):
    messages = state["messages"]
    if not messages or messages[0].type != "system":
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", call_model)
graph_builder.add_node("tools", ToolNode(TOOLS))
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "agent")

memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)


async def stream_agent_response(user_message: str, thread_id: str) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": thread_id}}
    input_state = {"messages": [{"role": "user", "content": user_message}]}

    async for event in graph.astream_events(input_state, config=config, version="v1"):
        kind = event["event"]

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                yield chunk.content

        elif kind == "on_tool_start":
            yield f"\n\n[Searching documents...]\n\n"