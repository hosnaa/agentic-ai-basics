"""
Tutorial 4: Agentic RAG with LangGraph

Builds a full self-correcting RAG pipeline as a LangGraph state graph:

  1. Fetch & split blog posts from the web.
  2. Embed chunks into a vector store with a retriever tool.
  3. Graph nodes: generate_query_or_respond, retrieve, rewrite_question, generate_answer.
  4. Conditional edge: grade_documents decides if retrieval is relevant
     (route to generate_answer) or needs rewriting (route to rewrite_question).
  5. Compile, visualise, and stream the graph.

Required API keys: GOOGLE_API_KEY (Gemini -- for the LLM; embeddings are local HuggingFace)

Reference: https://docs.langchain.com/oss/python/langgraph/agentic-rag
"""

from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain_classic.tools.retriever import create_retriever_tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# Pydantic: BaseModel defines a validated schema; Field adds constraints/descriptions
from pydantic import BaseModel, Field

load_dotenv()

BLOG_URLS = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
    "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
]
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
LLM_ID = "google_genai:gemini-2.5-flash-lite"
GRAPH_PNG_PATH = "my_agent_graph.png"


# ============================================================
# Section: Data Ingestion (Fetch, Split, Embed)
# ============================================================

def fetch_and_index_blogs(
    urls: list[str] = BLOG_URLS,
) -> tuple[InMemoryVectorStore, object]:
    """Load blog posts, chunk them with tiktoken, embed, and create a retriever tool.

    Returns:
        (vectorstore, retriever_tool) tuple.
    """
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=50
    )
    doc_splits = text_splitter.split_documents(docs_list)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = InMemoryVectorStore.from_documents(
        documents=doc_splits, embedding=embeddings
    )
    retriever = vectorstore.as_retriever()

    # Wraps the retriever into a named tool so the LLM can decide when to invoke it
    retriever_tool = create_retriever_tool(
        retriever,
        "retrieve_blog_posts",
        "Search and return information about Lilian Weng blog posts.",
    )
    return vectorstore, retriever_tool


# ============================================================
# Section: LLM Instances
# ============================================================

response_llm = init_chat_model(LLM_ID, temperature=0)
grader_llm = init_chat_model(LLM_ID, temperature=0)


# ============================================================
# Section: Prompt Templates
# ============================================================

REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question:"
)

GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)

GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


# ============================================================
# Section: Pydantic Schema for Structured Grading Output
# ============================================================

class GradeDocuments(BaseModel):
    """Binary relevance grade for a retrieved document."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


# ============================================================
# Section: Graph Nodes
# ============================================================
# Node functions must be at module level for LangGraph serialisation.

_retriever_tool_ref = None  # set at graph-build time


def generate_query_or_respond(state: MessagesState):
    """Decide whether to retrieve (via tool call) or respond directly.

    The LLM is given access to the retriever tool via bind_tools.
    state["messages"] carries the full conversation history.
    """
    response = response_llm.bind_tools([_retriever_tool_ref]).invoke(state["messages"])
    return {"messages": [response]}


def rewrite_question(state: MessagesState):
    """Rewrite the original user question to improve retrieval.

    Rewrites target better retrieval, not changed intent --
    always reformulates from messages[0] (the original question).
    """
    question = state["messages"][0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_llm.invoke([{"role": "user", "content": prompt}])
    return {"messages": [HumanMessage(content=response.content)]}


def generate_answer(state: MessagesState):
    """Generate a concise answer using the original question + last retrieved context."""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_llm.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}


# ============================================================
# Section: Conditional Edge -- Document Grading
# ============================================================

def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Grade retrieved documents for relevance; route accordingly.

    Uses structured output (GradeDocuments) to force a binary yes/no.
    - 'yes' -> generate_answer node
    - 'no'  -> rewrite_question node (re-retrieval loop)

    grade_documents is a conditional *edge*, not a node: the graph
    passes through it for routing but does not stop to accumulate state.
    """
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = grader_llm.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    score = response.binary_score
    print(f"Relevance score: {score}")

    if score == "yes":
        return "generate_answer"
    return "rewrite_question"


# ============================================================
# Section: Graph Assembly
# ============================================================

def build_graph(retriever_tool) -> StateGraph:
    """Wire nodes and edges into a compiled LangGraph StateGraph.

    Graph topology:
        START -> generate_query_or_respond
            --[tools_condition]--> retrieve --[grade_documents]--> generate_answer | rewrite_question
            --[END]-->              END
        rewrite_question -> generate_query_or_respond  (loop)
        generate_answer  -> END

    Args:
        retriever_tool: The retriever tool created from the vector store.

    Returns:
        Compiled LangGraph graph ready for .stream() / .invoke().
    """
    global _retriever_tool_ref
    _retriever_tool_ref = retriever_tool

    workflow = StateGraph(MessagesState)

    # Nodes
    workflow.add_node(generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retriever_tool]))
    workflow.add_node(rewrite_question)
    workflow.add_node(generate_answer)

    # Edges
    workflow.add_edge(START, "generate_query_or_respond")
    workflow.add_conditional_edges(
        "generate_query_or_respond",
        tools_condition,
        {
            "tools": "retrieve",  # path 1: invoke the retriever tool
            END: END,             # path 2: respond directly, no retrieval needed
        },
    )
    workflow.add_conditional_edges("retrieve", grade_documents)
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("rewrite_question", "generate_query_or_respond")

    return workflow.compile()


# ============================================================
# Section: Visualisation & Execution
# ============================================================

def save_graph_png(graph, output_path: str = GRAPH_PNG_PATH) -> None:
    """Render the graph topology to a PNG file."""
    png_data = graph.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)
    print(f"Graph saved to {output_path}")


def run_query(graph, query: str) -> None:
    """Stream a user query through the graph and print each node's output."""
    for chunk in graph.stream(
        {"messages": [{"role": "user", "content": query}]}
    ):
        for node, update in chunk.items():
            print("Update from node", node)
            update["messages"][-1].pretty_print()
            print("\n\n")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    vectorstore, retriever_tool = fetch_and_index_blogs()
    graph = build_graph(retriever_tool)
    save_graph_png(graph)
    run_query(graph, "What does Lilian Weng say about types of reward hacking?")
