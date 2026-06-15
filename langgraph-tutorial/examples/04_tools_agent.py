"""04 — A tool-using agent (the ReAct loop), built by hand.

This is the heart of "agents". The LLM can decide to call a tool; we run the
tool; we feed the result back; the LLM decides what to do next — looping until
it produces a final answer.

The loop looks like:

        +-----------+   wants a tool?   +-------+
  START | chatbot   | ----------------> | tools |
        | (Claude)  | <---------------- |       |
        +-----------+    tool result    +-------+
              | no tool wanted
              v
             END

Build it by hand here to understand it; example 06 shows the one-line shortcut.
"""

from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# A "tool" is just a Python function with the @tool decorator. The docstring and
# type hints become the schema Claude sees, so write them clearly.
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers together."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two integers together."""
    return a + b


tools = [multiply, add]


class State(TypedDict):
    messages: Annotated[list, add_messages]


# bind_tools tells Claude which tools exist and their input schemas.
llm = ChatAnthropic(model="claude-opus-4-8").bind_tools(tools)


def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))   # prebuilt node: runs requested tools

builder.add_edge(START, "chatbot")

# `tools_condition` is a prebuilt router: if Claude's last message contains tool
# calls, route to the "tools" node; otherwise route to END.
builder.add_conditional_edges("chatbot", tools_condition)

# After tools run, loop back to the chatbot so it can use the results.
builder.add_edge("tools", "chatbot")

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "What is 12 * 7, and then add 5 to the result?"}]}
    )
    # Print the whole trace so you can see the reasoning + tool calls + answer.
    for message in result["messages"]:
        message.pretty_print()
