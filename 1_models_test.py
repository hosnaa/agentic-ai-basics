"""
Tutorial 1-B: Model Connection Testing

Smoke-test various LLM providers through LangChain's unified
`init_chat_model` interface. Validates API keys and basic invocation.

Required API keys (depends on which providers you uncomment):
  - GOOGLE_API_KEY   (Gemini)
  - ANTHROPIC_API_KEY (Claude)
  - GROQ_API_KEY      (Groq -- Llama, Qwen)
"""
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


# ============================================================
# Section: Environment Setup
# ============================================================

load_dotenv()


# ============================================================
# Section: Connection Test
# ============================================================

def test_connection(name: str, model_id: str, provider: str) -> None:
    """Send a minimal prompt to *model_id* via *provider* and print pass/fail.

    Args:
        name: Human-friendly label shown in the console output.
        model_id: Provider-specific model identifier.
        provider: LangChain model-provider key (e.g. "google_genai", "groq").
    """
    print(f"Testing {name}...", end=" ")
    try:
        llm = init_chat_model(model_id, model_provider=provider, temperature=0)
        response = llm.invoke("Say 'Hello' and nothing else.")
        print(f"✅ PASS: {response.content}")
    except Exception as e:
        print(f"❌ FAIL: {e}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    # Uncomment to test other providers:
    # test_connection("Gemini", "gemini-2.5-flash-lite", "google_genai")
    # test_connection("Claude Opus", "claude-opus-4-6", "anthropic")
    # test_connection("Groq (Llama 3.3)", "llama-3.3-70b-versatile", "groq")

    test_connection("Qwen 3 (Groq)", "qwen/qwen3-32b", "groq")
