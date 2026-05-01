"""
Tutorial 5: Guardrails & Human-in-the-Loop (HITL)

Demonstrates two safety patterns for LangChain agents:
  1. PII Middleware -- redact, mask, or block sensitive data before it reaches the model.
  2. HITL Middleware -- pause execution on sensitive tool calls and wait for human approval.

Required API keys: GOOGLE_API_KEY (Gemini)
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, PIIMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

MODEL = "google_genai:gemini-2.5-flash-lite"


# ============================================================
# Section: PII Guardrail Middleware
# ============================================================
def run_pii_guardrail():
    """Create an agent with PII middleware that redacts, masks, or blocks sensitive data."""
    agent = create_agent(
        model=MODEL,
        tools=[],
        middleware=[
            # Redact emails in user input before sending to model
            PIIMiddleware(
                "email",
                strategy="redact",
                apply_to_input=True,
            ),
            # Mask credit cards in user input
            PIIMiddleware(
                "credit_card",
                strategy="mask",
                apply_to_input=True,
            ),
            # Block API keys - raise error if detected
            PIIMiddleware(
                "api_key",
                detector=r"sk-[a-zA-Z0-9]{32}",
                strategy="block",
                apply_to_input=True,
            ),
        ],
    )

    # When user provides PII, it will be handled according to the strategy
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "My email is john.doe@example.com and card is 5105-1051-0510-5100",
                }
            ]
        }
    )
    return result


# ============================================================
# Section: Human-in-the-Loop (HITL) Middleware
# ============================================================

def run_hitl_agent() -> None:
    """Demonstrate HITL: the agent pauses on sensitive tool calls and waits for approval.

    Uses an InMemorySaver checkpointer so the conversation state persists
    across the interrupt boundary. A thread_id identifies the frozen state
    the LLM should return to after authorisation.
    """
    agent = create_agent(
        model=MODEL,
        tools=[],
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "send_email": True,       # Require approval
                    "delete_database": True,   # Require approval
                    "search": False,           # Auto-approve
                }
            ),
        ],
        checkpointer=InMemorySaver(),  # Persist state across interrupts
    )

    config = {"configurable": {"thread_id": "some_id"}}

    # Agent will pause and wait for approval before executing sensitive tools
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Send an email to the team"}]},
        config=config,
    )

    # Hard-coded approval to continue; in production the decision comes from
    # actual human interaction (UI button, Slack message, etc.)
    result = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}),
        config=config,  # Same thread ID to resume the paused conversation
    )
    print(result)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    run_pii_guardrail()
    run_hitl_agent()
