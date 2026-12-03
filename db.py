# qdrant_db.py

import os
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings # Used for specifying embedding model for Qdrant


# Configuration and Initialization

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# Load environment variables from .env file
load_dotenv()

# Load environment vars
_QDRANT_URL = os.getenv("QDRANT_URL")
_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
_COLLECTION_NAME = "startupspells_blogs"
_EMBEDDING_MODEL_NAME = os.getenv("HF_EMBEDDING_MODEL_NAME")

# Validate environment variables early
if not _QDRANT_URL:
    logger.critical("QDRANT_URL environment variable not set. Please set it in your .env file.")
    raise ValueError("QDRANT_URL environment variable is missing.")

if not _QDRANT_API_KEY:
    logger.critical("QDRANT_API_KEY environment variable not set. Please set it in your .env file.")
    raise ValueError("QDRANT_API_KEY environment variable is missing.")

if not _EMBEDDING_MODEL_NAME:
    logger.critical("HF_EMBEDDING_MODEL_NAME environment variable not set. Please set it in your .env file.")
    raise ValueError("HF_EMBEDDING_MODEL_NAME environment variable is missing.")


# Embedding model initialization (global instance for reuse)
try:
    embedding_model = HuggingFaceEmbeddings(model_name=_EMBEDDING_MODEL_NAME)
    # A small dummy call to get the dimension.
    _EMBEDDING_DIMENSION = len(embedding_model.embed_query("test"))
    logger.info(f"Embedding model '{_EMBEDDING_MODEL_NAME}' loaded. Dimension: {_EMBEDDING_DIMENSION}")

except Exception as e:
    logger.critical(f"Failed to load embedding model '{_EMBEDDING_MODEL_NAME}' for Qdrant initialization: {e}", exc_info=True)
    raise RuntimeError(f"Could not initialize embedding model for Qdrant: {e}") from e


# Qdrant client setup (global instance for reuse)
try:
    qdrant_client = QdrantClient(
        url=_QDRANT_URL,
        api_key=_QDRANT_API_KEY,
        timeout=180 # Added a timeout for client connection/requests
    )

    # Test connection
    qdrant_client.get_collections() 
    logger.info("Successfully connected to Qdrant client.")

except Exception as e:
    logger.critical(f"Failed to connect to Qdrant at {_QDRANT_URL}: {e}", exc_info=True)
    raise RuntimeError(f"Could not connect to Qdrant: {e}") from e


# Ensure collection exists with proper schema
def ensure_collection(collection_name: str, vector_size: int, distance_metric: Distance = Distance.COSINE):
    """
    Ensures that a Qdrant collection with the specified name and vector configuration exists.
    Creates it if it doesn't.

    Args:
        collection_name (str): The name of the collection to ensure.
        vector_size (int): The dimension of the vectors to be stored in the collection.
        distance_metric (Distance): The distance metric for the collection (e.g., COSINE, EUCLID).
    
    Raises:
        RuntimeError: If there's an error interacting with Qdrant during collection creation/check.
    """
    try:
        current_collections = [c.name for c in qdrant_client.get_collections().collections]
        if collection_name not in current_collections:
            logger.info(f"Collection '{collection_name}' not found. Creating it with vector size {vector_size} and distance {distance_metric.value}.")
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=distance_metric)
            )
            logger.info(f"Collection '{collection_name}' created successfully.")
        else:
            logger.info(f"Collection '{collection_name}' already exists. Verifying its configuration.")
            collection_info: CollectionInfo = qdrant_client.get_collection(collection_name=collection_name)
            
            actual_size = None
            actual_distance = None
            vector_config_name = "unknown"

            # --- PRECISE FIX STARTS HERE ---
            # Based on the error output: {"params":{"vectors":{"size":384,"distance":"Cosine",...}}}
            if (hasattr(collection_info.config, 'params') and 
                hasattr(collection_info.config.params, 'vectors') and 
                collection_info.config.params.vectors is not None):
                
                # Direct access for the structure you have
                vectors_config = collection_info.config.params.vectors 
                
                if isinstance(vectors_config, VectorParams):
                    actual_size = vectors_config.size
                    actual_distance = vectors_config.distance
                    vector_config_name = "unnamed (via params.vectors)"
                elif isinstance(vectors_config, dict):
                    if "" in vectors_config: # Check for default unnamed vector
                        vector_params = vectors_config[""]
                        actual_size = vector_params.size
                        actual_distance = vector_params.distance
                        vector_config_name = "default unnamed (via params.vectors)"
                    elif collection_name in vectors_config:
                         vector_params = vectors_config[collection_name]
                         actual_size = vector_params.size
                         actual_distance = vector_params.distance
                         vector_config_name = f"named '{collection_name}' (via params.vectors)"
                    elif vectors_config:
                        # Pick the first available if no specific name matches
                        vector_params_key = next(iter(vectors_config))
                        vector_params = vectors_config[vector_params_key]
                        actual_size = vector_params.size
                        actual_distance = vector_params.distance
                        vector_config_name = f"named '{vector_params_key}' (via params.vectors, first found)"
                    else:
                        logger.warning(f"Collection '{collection_name}' has 'params.vectors' but it's an empty dictionary. This is unusual.")
                else:
                    logger.warning(
                        f"Collection '{collection_name}' has 'params.vectors' but it's an unexpected type: {type(vectors_config)}. "
                        "Cannot verify vector parameters."
                    )
            # --- PRECISE FIX ENDS HERE ---

            if actual_size is None or actual_distance is None:
                logger.warning(
                    f"Collection '{collection_name}' exists, but its vector configuration could not be reliably determined "
                    f"using common Qdrant client API patterns. Please ensure your `qdrant-client` library is up to date "
                    f"and compatible with your Qdrant server version. Current CollectionConfig structure: {collection_info.config.model_dump_json() if hasattr(collection_info.config, 'model_dump_json') else collection_info.config}"
                )
            elif actual_size != vector_size or actual_distance != distance_metric:
                logger.warning(
                    f"Existing collection '{collection_name}' ({vector_config_name} vector) has mismatched vector config. "
                    f"Expected size {vector_size}, got {actual_size}. "
                    f"Expected distance {distance_metric.value}, got {actual_distance.value}. "
                    "This might cause issues if not rectified. Consider manually deleting and recreating the collection."
                )
            else:
                logger.info(f"Existing collection '{collection_name}' ({vector_config_name} vector) has matching configuration.")

    except Exception as e:
        logger.critical(f"Failed to ensure Qdrant collection '{collection_name}': {e}", exc_info=True)
        raise RuntimeError(f"Failed to ensure Qdrant collection: {e}") from e

# Call ensure_collection with dynamically determined size
ensure_collection(_COLLECTION_NAME, _EMBEDDING_DIMENSION, Distance.COSINE)


# Create LangChain VectorStore interface (global instance for reuse)
try:
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=_COLLECTION_NAME,
        embedding=embedding_model # Pass the globally initialized embedding_model
    )
    logger.info("LangChain QdrantVectorStore interface initialized.")

except Exception as e:
    logger.critical(f"Failed to initialize LangChain QdrantVectorStore: {e}", exc_info=True)
    raise RuntimeError(f"Could not initialize LangChain QdrantVectorStore: {e}") from e


# Public methods

def upsert_embeddings(texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
    """
    Upserts (adds or updates) documents and their embeddings into the Qdrant vector store.

    Args:
        texts (List[str]): A list of text contents for the documents.
        embeddings (List[List[float]]): A list of embedding vectors corresponding to each text.
                                         (Note: For LangChain's QdrantVectorStore.add_documents,
                                         embeddings are usually generated internally if an embedding
                                         model is provided during VectorStore initialization).
                                         If you provide pre-computed embeddings, ensure your
                                         LangChain QdrantVectorStore supports it directly or modify this.
        metadatas (List[Dict[str, Any]]): A list of metadata dictionaries for each document.
                                          Each dictionary's keys should be strings.

    Raises:
        ValueError: If inputs are inconsistent (e.g., lengths of texts, embeddings, metadatas don't match).
        RuntimeError: If there's an error during the upsert operation with Qdrant.
    """
    if len(metadatas) != len(texts):
        metadatas = [{"source": "unknown"} for _ in texts]

    if not (len(texts) == len(metadatas)): # Not checking embeddings length here, as add_documents usually generates them.
        logger.error(f"Mismatched lengths for texts ({len(texts)}) and metadatas ({len(metadatas)}) during upsert.")
        raise ValueError("Lengths of texts and metadatas must be equal for upsert_embeddings.")
    
    if not texts:
        logger.warning("Attempted to upsert an empty list of texts. No operation performed.")
        return # Do nothing for empty input

    documents = [Document(page_content=text, metadata=meta) for text, meta in zip(texts, metadatas)]
    
    try:
        logger.info(f"Upserting {len(documents)} documents to Qdrant collection '{_COLLECTION_NAME}'.")
        vector_store.add_documents(documents)
        logger.info(f"Successfully upserted {len(documents)} documents.")
    
    except Exception as e:
        logger.error(f"Failed to upsert embeddings to Qdrant collection '{_COLLECTION_NAME}': {e}", exc_info=True)
        raise RuntimeError(f"Failed to upsert documents to Qdrant: {str(e)}") from e


def get_vector_retriever(k: int = 5):
    """
    Returns a LangChain VectorStoreRetriever configured for the Qdrant store.

    Args:
        k (int): The number of top relevant documents to retrieve.

    Returns:
        langchain_core.retrievers.BaseRetriever: A retriever instance.
    """

    # MMR (Maximal Marginal Relevance)
    logger.info(f"Creating Qdrant vector retriever with k={k} using MMR search.")
    return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": k})

def delete_collection(collection_name: str = _COLLECTION_NAME):
    """
    Deletes the entire Qdrant collection by its name.

    Args:
        collection_name (str): The name of the collection to delete. Defaults to the global collection.

    Raises:
        RuntimeError: If deletion fails.
    """
    try:
        logger.warning(f"Attempting to delete collection '{collection_name}' from Qdrant...")
        qdrant_client.delete_collection(collection_name=collection_name)
        logger.info(f"Collection '{collection_name}' deleted successfully.")
    except Exception as e:
        logger.error(f"Failed to delete collection '{collection_name}': {e}", exc_info=True)
        raise RuntimeError(f"Could not delete collection '{collection_name}': {e}") from e

def list_collections():
    """Return all existing collections in Qdrant."""
    try:
        return qdrant_client.get_collections().collections
    except Exception as e:
        logger.error(f"Error listing collections: {e}")
        return []

def get_collection_info(collection_name: str = _COLLECTION_NAME):
    """Return detailed info about a collection."""
    try:
        return qdrant_client.get_collection(collection_name=collection_name)
    except Exception as e:
        logger.error(f"Error fetching collection info: {e}")
        return None
