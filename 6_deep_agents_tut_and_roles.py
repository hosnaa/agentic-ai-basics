"""
Tutorial 6: Deep Agents, Subagents & Role-Based Tool Registry

Three progressively complex patterns for multi-agent research:

1. **Main Agent** -- single deep agent with a search tool.
2. **Subagent** -- main agent delegates to a research subagent.
3. **Tool Registry + JSON Roles** -- tools registered by name, subagent roles
   loaded from a JSON config, tools resolved at runtime.

Required API keys:
  - TAVILY_API_KEY             (Tavily web search)
  - GOOGLE_API_KEY             (Gemini -- approach 1)
  - ANTHROPIC_API_KEY          (Claude -- approaches 2 & 3)
  - JSON roles may reference additional models (see test_agent_roles.json)
"""

import json
from typing import Literal

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient()
TOOL_REGISTRY: dict = {}
ROLES_JSON_PATH = "agent_roles.json"
MODEL_ID = "gemini-2.5-flash-lite"

# ============================================================
# Section: Search Tools
# ============================================================

@tool
def quick_internet_search(
    query: str,
    topic: Literal["news", "general", "finance"] = "general",
):
    """Quick web search for basic facts. Use for simple questions."""
    return tavily_client.search(
        query,
        max_results=2,
        topic=topic,
        search_depth="basic",
        include_raw_content=False,
    )


@tool
def deep_search(
    query: str,
    topic: Literal["news", "general", "finance"] = "general",
):
    """Deep search. Use for more complex research."""
    search_results = tavily_client.search(
        query=query,
        max_results=3,
        search_depth="advanced",
        include_raw_content=False,
        max_primary_web_results=2,
    )
    # Simple synthesis (in prod, could chain more tools/filesystem)
    analysis = f"Deep analysis of '{query}':\n\nKey findings:\n"
    for result in search_results.get("results", [])[:5]:
        analysis += f"- {result['title']}: {result['content'][:200]}...\n"
    return analysis


# ============================================================
# Section: Approach 1 -- Single Main Agent
# ============================================================

def run_main_agent():
    """Single deep agent with one search tool and a research-focused prompt."""
    research_instructions = (
        "You are an expert researcher. Your job is to conduct thorough "
        "research and then write a polished report.\n\n"
        "You have access to an internet search tool as your primary means "
        "of gathering information.\n\n"
        "## internet_search\n"
        "Use this to search for a given query. You are limited to 1-2 results "
        "per call, but you can choose the topic and whether raw content is included.\n\n"
        "IMPORTANT: If you made a todo list, start your response with 'TODOLIST' "
        "followed by the list. Otherwise start with 'NO TODO LIST WAS MADE'."
    )
    single_deep_agent = create_deep_agent(
        model=mMODEL_ID,
        tools=[quick_internet_search],
        system_prompt=research_instructions,
    )
    return single_deep_agent


# ============================================================
# Section: Approach 2 -- Main Agent + Subagent
# ============================================================

def run_subagent_approach():
    """Main agent delegates complex queries to a dedicated research subagent."""
    research_subagent = {
        "name": "research subagent",
        "description": "used to search for more in depth question",
        "system_prompt": "you are a great researcher",
        "tools": [quick_internet_search],
        "model": MODEL_ID,
    }
    deep_agent = create_deep_agent(
        subagents=[research_subagent],
        name="main-agent",
    )
    return deep_agent


# ============================================================
# Section: Approach 3 -- Tool Registry + JSON-Defined Roles
# ============================================================

def build_tool_registry() -> dict:
    """Register available tools by name for JSON-based role resolution."""
    TOOL_REGISTRY["quick_search"] = quick_internet_search
    TOOL_REGISTRY["deep_analyze"] = deep_search
    return TOOL_REGISTRY


def load_subagents_from_json(
    roles_path: str = ROLES_JSON_PATH,
    registry: dict | None = None,
) -> list[dict]:
    """Load subagent role configs from JSON and resolve tool references.

    Each role in the JSON file lists tool names (strings). This function
    swaps those strings for the actual tool objects from the registry.

    Args:
        roles_path: Path to the JSON file with subagent definitions.
        registry: Name-to-tool mapping. Uses the global TOOL_REGISTRY if None.

    Returns:
        List of subagent config dicts with resolved tool objects.
    """
    if registry is None:
        registry = TOOL_REGISTRY

    with open(roles_path, "r") as f:
        subagents_config = json.load(f)

    subagents = []
    for config in subagents_config:
        resolved_tools = [registry[name] for name in config["tools"]]
        subagent = config.copy()
        subagent["tools"] = resolved_tools
        subagents.append(subagent)
    return subagents


def run_registry_agent(subagents: list[dict]) -> str:
    """Create a master deep agent that delegates to role-based subagents.

    Args:
        subagents: List of resolved subagent configs (tools already mapped).

    Returns:
        The final response content from the agent.
    """
    deep_agent = create_deep_agent(
        model=MODEL_ID,
        subagents=subagents,
        system_prompt="Master researcher. Plan with todos, delegate to right subagent.",
    )

    results = deep_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is LangGraph? Quick overview + deep analysis.",
                }
            ]
        }
    )
    return results["messages"][-1].content


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("\n===== Approach 1: Single Main Agent =====\n")
    agent1 = run_main_agent()
    print(f"Agent created: {agent1}")

    print("\n===== Approach 2: Subagent Delegation =====\n")
    agent2 = run_subagent_approach()
    print(f"Agent created: {agent2}")

    print("\n===== Approach 3: Tool Registry + JSON Roles =====\n")
    registry = build_tool_registry()
    subagents = load_subagents_from_json(registry=registry)
    response = run_registry_agent(subagents)
    print(response)
