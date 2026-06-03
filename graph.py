from typing import TypedDict
from typing import Annotated

from langgraph.graph import StateGraph
from langgraph.graph import START
from langgraph.graph import END

from langgraph.graph.message import add_messages

from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import AIMessage

from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

# -----------------------
# LLM
# -----------------------

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)

# -----------------------
# CHROMA
# -----------------------

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)

vectordb = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# -----------------------
# STATE
# -----------------------

class GraphState(TypedDict):

    messages: Annotated[list, add_messages]

    context: str


# -----------------------
# RETRIEVE
# -----------------------

def retrieve(state):

    question = state["messages"][-1].content

    docs = vectordb.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    return {
        "context": context
    }


# -----------------------
# GENERATE
# -----------------------

def generate(state):

    question = state["messages"][-1].content

    prompt = f"""
You are a helpful RAG assistant.

Use the context to answer.

Context:
{state["context"]}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return {
        "messages": [
            AIMessage(
                content=response.content
            )
        ]
    }


# -----------------------
# GRAPH
# -----------------------

workflow = StateGraph(GraphState)

workflow.add_node(
    "retrieve",
    retrieve
)

workflow.add_node(
    "generate",
    generate
)

workflow.add_edge(
    START,
    "retrieve"
)

workflow.add_edge(
    "retrieve",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)

memory = MemorySaver()

graph = workflow.compile(
    checkpointer=memory
)