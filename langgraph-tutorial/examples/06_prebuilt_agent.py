"""06 — The shortcut: `create_react_agent`.

Everything you wired up by hand in example 04 (an LLM node + a tools node + the
routing loop between them) is available as a single prebuilt graph. In real
projects, reach for this first; build the loop by hand (like 04) only when you
need custom control over the steps.
"""

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv()


@tool
def get_weather(city: str) -> str:
    """Return a short weather report for the given city."""
    # In a real app this would call a weather API. We fake it for the demo.
    return f"It's 72°F and sunny in {city}."


llm = ChatAnthropic(model="claude-opus-4-8")

# One line replaces the entire graph from example 04.
agent = create_react_agent(llm, tools=[get_weather])


if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "What's the weather in Paris?"}]}
    )
    print(result["messages"][-1].content)
