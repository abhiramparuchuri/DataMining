"""01 — Hello, Graph: the smallest possible LangGraph.

No LLM yet, so this runs instantly with no API key and no cost. The goal is
to internalize the three building blocks every LangGraph program has:

  1. STATE  — a shared dict that flows through the graph.
  2. NODES  — plain Python functions that read the state and return updates.
  3. EDGES  — wiring that says which node runs next.

This graph takes a number, adds one, then doubles it:  (3 + 1) * 2 = 8
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# 1. STATE: describe the shape of the data passing through the graph.
class State(TypedDict):
    value: int


# 2. NODES: each is a function (state) -> partial state update (a dict).
#    Whatever keys you return get merged back into the state.
def add_one(state: State) -> dict:
    new_value = state["value"] + 1
    print(f"  add_one: {state['value']} -> {new_value}")
    return {"value": new_value}


def double(state: State) -> dict:
    new_value = state["value"] * 2
    print(f"  double:  {state['value']} -> {new_value}")
    return {"value": new_value}


# 3. BUILD the graph: register the nodes, then connect them with edges.
builder = StateGraph(State)
builder.add_node("add_one", add_one)
builder.add_node("double", double)

builder.add_edge(START, "add_one")      # where execution begins
builder.add_edge("add_one", "double")   # add_one -> double
builder.add_edge("double", END)         # ...then finish

# 4. COMPILE turns the blueprint into a runnable graph.
graph = builder.compile()


if __name__ == "__main__":
    # 5. INVOKE runs the graph with an initial state.
    result = graph.invoke({"value": 3})
    print(f"Final state: {result}")     # -> {'value': 8}
