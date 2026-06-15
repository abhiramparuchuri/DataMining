"""05 — Memory across turns with a checkpointer.

Graphs are stateless by default: every `invoke` starts from a blank slate, so a
chatbot would forget everything between calls. A *checkpointer* saves the state
after each step, keyed by a `thread_id`. Re-invoking with the same thread_id
resumes that conversation — giving you memory.

This script tells Claude a name, then in a SEPARATE call asks it to recall the
name. It works because both calls share thread_id "demo-1".
"""

from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = ChatAnthropic(model="claude-opus-4-8")


def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# MemorySaver stores checkpoints in RAM. For conversations that survive restarts,
# use a persistent checkpointer (e.g. langgraph-checkpoint-sqlite).
graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    # The thread_id selects which conversation we're continuing. Change it and
    # the bot starts fresh with no memory of the name.
    config = {"configurable": {"thread_id": "demo-1"}}

    # Turn 1: introduce a name.
    graph.invoke({"messages": [{"role": "user", "content": "My name is Abhiram."}]}, config)

    # Turn 2: a brand-new invoke — but same thread, so the history is restored.
    out = graph.invoke({"messages": [{"role": "user", "content": "What's my name?"}]}, config)
    print(out["messages"][-1].content)   # should mention "Abhiram"
