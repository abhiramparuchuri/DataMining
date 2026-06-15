# LangGraph for Beginners 🕸️🤖

A hands-on, zero-to-agent introduction to **LangGraph** — the library for building
stateful, multi-step LLM applications as *graphs*. Every concept is paired with a
tiny, runnable, heavily-commented script you can read top-to-bottom.

> New to all of this? Read this README once, then work through the `examples/`
> folder in numeric order. Each file builds on the previous one.

---

## What is LangGraph (and why should you care)?

A single call to an LLM ("prompt in → text out") is great for one-shot tasks. But
real applications need to do things like:

- call a tool, look at the result, then decide what to do next,
- loop until a task is actually finished,
- remember earlier turns of a conversation,
- branch down different paths depending on the input,
- pause to ask a human for approval.

LangGraph lets you express all of that as a **graph**: a set of steps (nodes) wired
together with rules (edges) that pass a shared piece of data (state) between them.
If you've ever drawn a flowchart, you already understand the mental model.

LangGraph is built by the LangChain team and works with any LLM. In this tutorial
we use **Claude** (Anthropic).

---

## The mental model: State, Nodes, Edges

Everything in LangGraph is one of three things:

| Concept   | What it is                                                            | In code                              |
|-----------|----------------------------------------------------------------------|--------------------------------------|
| **State** | A shared dictionary that flows through the graph. Each step reads it and returns updates. | A `TypedDict`                        |
| **Node**  | A unit of work. Just a Python function: `state in → state update out`. | `builder.add_node("name", fn)`       |
| **Edge**  | Wiring that decides which node runs next. Can be fixed or conditional. | `builder.add_edge(a, b)` / `add_conditional_edges(...)` |

You **build** a graph, **compile** it, then **invoke** it:

```python
builder = StateGraph(State)        # 1. declare the state shape
builder.add_node("step", my_fn)    # 2. add nodes
builder.add_edge(START, "step")    # 3. wire them with edges
builder.add_edge("step", END)
graph = builder.compile()          # 4. compile
graph.invoke({...})                # 5. run
```

`START` and `END` are two special built-in nodes marking where execution begins and
ends.

---

## Setup (5 minutes)

You need **Python 3.10+** and an **Anthropic API key**.

```bash
# 1. (recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. set your API key
cp .env.example .env             # then edit .env and paste your key
```

Get an API key from <https://console.anthropic.com/>. The example scripts load it
from `.env` automatically via `python-dotenv`.

> 💡 **Save money while learning.** The examples default to `claude-opus-4-8`. Since
> you'll be running them repeatedly, you can switch to the cheaper, faster
> `claude-haiku-4-5` — just change the model string in `ChatAnthropic(model=...)`.

---

## The learning path

Work through these in order. Run each with `python examples/<file>`.

| # | File | What you'll learn | Uses an LLM? |
|---|------|-------------------|:---:|
| 01 | [`01_hello_graph.py`](examples/01_hello_graph.py) | State, nodes, edges — the absolute basics, no LLM | ❌ |
| 02 | [`02_chatbot.py`](examples/02_chatbot.py) | The `messages` state + reducer pattern; a 1-node chatbot | ✅ |
| 03 | [`03_conditional_routing.py`](examples/03_conditional_routing.py) | Conditional edges: making the graph branch | ❌ |
| 04 | [`04_tools_agent.py`](examples/04_tools_agent.py) | Tool calling + the ReAct loop, built by hand | ✅ |
| 05 | [`05_memory_checkpointer.py`](examples/05_memory_checkpointer.py) | Persistence: remembering the conversation across calls | ✅ |
| 06 | [`06_prebuilt_agent.py`](examples/06_prebuilt_agent.py) | `create_react_agent`: the one-line shortcut for #04 | ✅ |

Run example 1 first — it has no LLM and no API cost, so it's the fastest way to
confirm your install works:

```bash
python examples/01_hello_graph.py
# Expected: Final state: {'value': 8}
```

---

## Key terms glossary

- **Reducer** — a function that controls *how* a state key is updated. The most
  common one is `add_messages`, which **appends** new messages instead of
  overwriting the list. Without it, each node would erase the conversation history.
- **ReAct loop** — "Reason + Act." The LLM reasons, optionally calls a tool, sees
  the result, and reasons again — looping until done. This is what makes an "agent."
- **Checkpointer** — storage that saves the graph's state after every step so it can
  be resumed later. Keyed by a `thread_id`. `MemorySaver` keeps it in RAM; for
  production use the SQLite or Postgres checkpointers.
- **`ToolNode`** — a prebuilt node that executes whatever tools the LLM asked for.
- **`tools_condition`** — a prebuilt router: "if the LLM requested a tool, go to the
  tools node; otherwise finish."
- **Thread** — one independent conversation/session, identified by a `thread_id`.

---

## Where to go next

- **Streaming** — use `graph.stream(...)` instead of `graph.invoke(...)` to see
  tokens and steps as they happen (great for chat UIs).
- **Human-in-the-loop** — compile with `interrupt_before=["tools"]` to pause the
  graph for approval before a sensitive action runs.
- **Persistent memory** — swap `MemorySaver` for
  [`langgraph-checkpoint-sqlite`](https://pypi.org/project/langgraph-checkpoint-sqlite/)
  to keep conversations across restarts.
- **Official docs & tutorials** — <https://langchain-ai.github.io/langgraph/>
- **LangGraph Studio** — a visual debugger for inspecting your graphs.

Happy graphing! When you're comfortable with examples 01–06, try modifying one:
add a new tool to `04`, or a third branch to `03`.
