"""Retrieval-Augmented Generation (RAG) utilities and tool.

This module builds an in-memory RAG pipeline that:
- Loads CSV documents from `RAG_DATA_DIR` (default: "data").
- Splits documents into chunks using RecursiveCharacterTextSplitter.
- Embeds chunks with Together AI's BAAI/bge-large-en-v1.5 and stores vectors in an in-memory Qdrant store.
- Exposes a LangChain Tool `retrieve_information` that retrieves relevant
  context and generates a response constrained to that context.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List, TYPE_CHECKING

from langchain_community.vectorstores import Qdrant
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

if TYPE_CHECKING:
    from langchain_core.retrievers import BaseRetriever
    from langgraph.graph import CompiledGraph
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_together import ChatTogether, TogetherEmbeddings
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

from ollama_deep_researcher.configuration import Configuration
from ollama_deep_researcher.llm import get_llm, get_embedding_model


class _RAGState(TypedDict):
    """State schema for the simple two-step RAG graph: retrieve then generate."""
    question: str
    context: List[Document]
    response: str


def _build_retriever(
    data_dir: str, configurable: Configuration, k: int = 3
) -> BaseRetriever:
    """Build and return a RAG retriever from documents in data_dir.

    Steps:
    1) Load CSV files from `data_dir` (best-effort).
    2) Split documents into chunks.
    3) Create embeddings with embedding model and an in-memory Qdrant vector store retriever.

    Args:
        data_dir: Directory containing documents to load
        configurable: Configuration object
        k: Number of documents to retrieve

    Returns:
        Retriever instance
    """
    # Load CSV and PDF files from data directory
    documents = []
    try:
        for file in os.listdir(data_dir):
            file_path = os.path.join(data_dir, file)
            if file.endswith(".csv"):
                with open(file_path, "r") as f:
                    documents.append(Document(page_content=f.read(), metadata={"source": file}))
            elif file.endswith(".pdf"):
                # Load PDF using PyMuPDFLoader
                loader = PyMuPDFLoader(file_path)
                pdf_docs = loader.load()
                # Add source metadata to each document
                for doc in pdf_docs:
                    doc.metadata["source"] = file
                documents.extend(pdf_docs)
    except Exception as e:
        print(f"Warning: Error loading documents from {data_dir}: {e}")
        documents = []

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=configurable.rag_chunk_size,
        chunk_overlap=configurable.rag_chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents) if documents else []

    if not chunks:
        # Return a dummy retriever that returns empty list
        from langchain_core.retrievers import BaseRetriever
        from langchain_core.callbacks import CallbackManagerForRetrieverRun
        
        class EmptyRetriever(BaseRetriever):
            def _get_relevant_documents(
                self, query: str, *, run_manager: CallbackManagerForRetrieverRun
            ) -> List[Document]:
                return []
            
            @property
            def _lc_kwargs(self):
                return {}
        
        return EmptyRetriever()

    # Create embedding model
    embedding_model = get_embedding_model(configurable)

    # Embeddings and vector store (in-memory Qdrant)
    qdrant_vectorstore = Qdrant.from_documents(
        documents=chunks, embedding=embedding_model, location=":memory:"
    )
    retriever = qdrant_vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever


def _build_rag_graph(data_dir: str, configurable: Configuration) -> CompiledGraph:
    """Construct and compile a minimal RAG graph.

    Steps:
    1) Build retriever
    2) Define a chat prompt and generation model.
    3) Wire a two-node graph: retrieve -> generate.
    """
    retriever = _build_retriever(data_dir, configurable)

    # Prompt and model
    human_template = (
        "\n#CONTEXT:\n{context}\n\nQUERY:\n{query}\n\n"
        "Use the provided context to answer the provided user query. "
        "Only use the provided context to answer the query. If you do not know the answer, "
        "or it's not contained in the provided context respond with \"I don't know\""
    )
    chat_prompt = ChatPromptTemplate.from_messages([("human", human_template)])
    
    # Create generator LLM
    generator_llm = get_llm(configurable, force_tool_calling=True)

    def retrieve(state: _RAGState) -> _RAGState:
        retrieved_docs = retriever.invoke(state["question"]) if retriever else []
        return {"context": retrieved_docs}  # type: ignore

    def generate(state: _RAGState) -> _RAGState:
        generator_chain = chat_prompt | generator_llm | StrOutputParser()
        response_text = generator_chain.invoke(
            {"query": state["question"], "context": state.get("context", [])}
        )
        return {"response": response_text}  # type: ignore

    graph_builder = StateGraph(_RAGState)
    graph_builder = graph_builder.add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    return graph_builder.compile()


@lru_cache(maxsize=1)
def _get_rag_graph():
    """Return a cached compiled RAG graph built from RAG_DATA_DIR."""
    data_dir = os.environ.get("RAG_DATA_DIR", "data")
    # Create a default config for the graph
    configurable = Configuration()
    return _build_rag_graph(data_dir, configurable)


def get_rag_retriever(configurable: Configuration) -> BaseRetriever:
    """Get a cached RAG retriever for the given configuration.

    Args:
        configurable: Configuration object containing RAG settings

    Returns:
        Retriever instance
    """
    # Resolve to absolute path when actually used (avoids blocking in async contexts)
    data_dir = str(Path(configurable.rag_data_dir).resolve())
    k = configurable.rag_k
    # Use a cache key based on data_dir and config
    cache_key = f"{data_dir}_{k}_{configurable.rag_chunk_size}_{configurable.rag_chunk_overlap}"
    
    # For now, build fresh each time (could be optimized with proper caching)
    return _build_retriever(data_dir, configurable, k)


@tool
def retrieve_information(
    query: Annotated[str, "query to ask the retrieve information tool"]
):
    """Use Retrieval Augmented Generation to retrieve information about AIE8 projects and domains."""
    graph = _get_rag_graph()
    result = graph.invoke({"question": query})
    # Prefer returning the response string if available
    if isinstance(result, dict) and "response" in result:
        return result["response"]
    return result

def retrieve_information_with_rag(query: str) -> _RAGState:
    """Retrieve information using the RAG graph."""
    graph = _get_rag_graph()
    result = graph.invoke({"question": query})
    return result
