from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from ollama_deep_researcher.lmstudio import ChatLMStudio
from ollama_deep_researcher.configuration import Configuration

def get_llm(configurable: Configuration, force_tool_calling: bool = False):
    """Helper function to initialize LLM based on configuration.

    Uses JSON mode if use_tool_calling is False, otherwise regular mode for tool calling.

    Args:
        configurable: Configuration object containing LLM settings

    Returns:
        Configured LLM instance
    """
    if configurable.llm_provider == "lmstudio":
        if configurable.use_tool_calling or force_tool_calling:
            return ChatLMStudio(
                base_url=configurable.lmstudio_base_url,
                model=configurable.local_llm,
                temperature=0,
            )
        else:
            return ChatLMStudio(
                base_url=configurable.lmstudio_base_url,
                model=configurable.local_llm,
                temperature=0,
                format="json",
            )
    else:  # Default to Ollama
        if configurable.use_tool_calling or force_tool_calling:
            return ChatOllama(
                base_url=configurable.ollama_base_url,
                model=configurable.local_llm,
                temperature=0,
            )
        else:
            return ChatOllama(
                base_url=configurable.ollama_base_url,
                model=configurable.local_llm,
                temperature=0,
                format="json",
            )

def get_embedding_model(configurable: Configuration):
    """Helper function to initialize embedding model based on configuration.

    Args:
        configurable: Configuration object containing embedding model settings

    Returns:
        Configured embedding model instance
    """

    model = getattr(configurable, "embedding_model", "mxbai-embed-large:latest")

    if configurable.llm_provider == "lmstudio":
        # LMStudio uses OpenAI-compatible API for embeddings
        return OpenAIEmbeddings(
            base_url=configurable.lmstudio_base_url,
            model=model,
        )
    else:  # Default to Ollama
        return OllamaEmbeddings(
            base_url=configurable.ollama_base_url,
            model=model,
        )
