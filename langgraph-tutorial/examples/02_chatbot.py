"""02 — A one-node chatbot backed by Claude.

This introduces the `messages` state pattern, which is the backbone of almost
every LangGraph chat and agent app you'll ever build.

Run it:  python examples/02_chatbot.py
(Requires ANTHROPIC_API_KEY in your .env file.)
"""

from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()  # reads ANTHROPIC_API_KEY from .env


# `add_messages` is a "reducer". Normally, returning a state key OVERWRITES it.
# With this reducer, messages returned by a node are APPENDED to the existing
# list instead — so the conversation history accumulates turn by turn.
class State(TypedDict):
    messages: Annotated[list, add_messages]


# The LLM. Swap "claude-opus-4-8" for "claude-haiku-4-5" to learn more cheaply.
llm = ChatAnthropic(model="claude-opus-4-8")


# Our single node: send the running message history to Claude, return its reply.
# Because of the add_messages reducer, returning [response] appends it.
def chatbot(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "In one sentence, what is LangGraph?"}]}
    )
    # result["messages"] holds the full history; the last item is Claude's reply.
    print(result["messages"][-1].content)
