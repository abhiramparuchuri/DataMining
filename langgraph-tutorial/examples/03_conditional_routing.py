"""03 — Conditional edges: let the graph branch.

So far our graphs ran in a straight line. Real apps need to make decisions.
A *router function* inspects the state and returns the NAME of the next node
to run. You wire it up with `add_conditional_edges`.

This graph routes a number to a different handler depending on whether it's
even or odd. No LLM needed.
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    number: int
    label: str


def classify(state: State) -> dict:
    # This node does no work itself — the decision happens in the edge below.
    # It exists so we have a single place to branch FROM.
    return {}


def handle_even(state: State) -> dict:
    return {"label": f"{state['number']} is even"}


def handle_odd(state: State) -> dict:
    return {"label": f"{state['number']} is odd"}


# A router returns a STRING. That string is looked up in the mapping passed to
# add_conditional_edges to decide which node runs next.
def route(state: State) -> str:
    return "even" if state["number"] % 2 == 0 else "odd"


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("handle_even", handle_even)
builder.add_node("handle_odd", handle_odd)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",       # branch out of this node...
    route,            # ...using this router function...
    {                 # ...mapping its return value to a destination node.
        "even": "handle_even",
        "odd": "handle_odd",
    },
)
builder.add_edge("handle_even", END)
builder.add_edge("handle_odd", END)

graph = builder.compile()


if __name__ == "__main__":
    for n in (4, 7):
        result = graph.invoke({"number": n, "label": ""})
        print(result["label"])
