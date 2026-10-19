"""Hybrid Qdrant storage for the Books RAG retrieval layer.

The synchronous API is suitable for scripts and batch ingestion.  The ``a*``
methods keep network and CPU-bound work off the caller's event loop and should
be used by API routes and agent workflows.
"""

import asyncio
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Union

# pyrefly: ignore [missing-import]
from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI, OpenAI
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from app.core.config import settings
from app.schemas.rag_schemas import RAGChunk, RAGSearchResult

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)

MetadataFilter = Optional[Union[str, list[str]]]


class QdrantVectorStore:
    """Store and retrieve book chunks with dense + BM25 hybrid search.

    Each chunk has a deterministic point ID, making repeated upserts idempotent.
    Dense embedding calls use OpenRouter's OpenAI-compatible API; sparse BM25
    vectors are generated locally with FastEmbed.
    """

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"
    _MAX_TOP_K = 100

    def __init__(
        self,
        location: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        client: Optional[QdrantClient] = None,
        openai_client: Optional[OpenAI] = None,
        async_openai_client: Optional[AsyncOpenAI] = None,
        sparse_model: Optional[SparseTextEmbedding] = None,
    ) -> None:
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self.embedding_dim = settings.EMBEDDING_DIMENSION
        self.target_location = location or settings.QDRANT_LOCATION
        self._validate_positive_int(self.embedding_dim, "embedding_dim")
        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("collection_name must not be empty")
        self.embedding_model = self._normalise_embedding_model(
            embedding_model or settings.OPENAI_EMBEDDING_MODEL
        )
        self._closed = False

        self.client = client or self._create_qdrant_client(api_key)
        self.openai_client, self.async_openai_client = self._create_embedding_clients(
            openai_client=openai_client,
            async_openai_client=async_openai_client,
        )
        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", None)
        self.sparse_model = sparse_model or SparseTextEmbedding(
            model_name="Qdrant/bm25",
            cache_dir=cache_dir,
        )
        self.ensure_collection_exists()


    @staticmethod
    def _normalise_embedding_model(model: str) -> str:
        if not model or not model.strip():
            raise ValueError("embedding_model must not be empty")
        model = model.strip()
        return f"openai/{model}" if "text-embedding" in model and not model.startswith("openai/") else model


    def _create_qdrant_client(self, api_key: Optional[str]) -> QdrantClient:
        if self.target_location == ":memory:":
            logger.info("Using in-memory Qdrant storage.")
            return QdrantClient(location=":memory:")
        if self.target_location.startswith(("http://", "https://")):
            logger.info("Connecting to Qdrant at %s", self.target_location)
            return QdrantClient(url=self.target_location, api_key=api_key or settings.QDRANT_API_KEY)

        logger.info("Using local Qdrant storage at %s", self.target_location)
        return QdrantClient(path=self.target_location)


    def _create_embedding_clients(
        self,
        openai_client: Optional[OpenAI],
        async_openai_client: Optional[AsyncOpenAI],
    ) -> tuple[OpenAI, Optional[AsyncOpenAI]]:
        if openai_client:
            # An injected sync client is sufficient for synchronous use and tests.
            return openai_client, async_openai_client

        api_key = settings.OPENROUTER_API_KEY
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for dense embeddings")

        base_url = settings.OPENROUTER_BASE_URL.rstrip("/")
        common_options: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "timeout": 20.0,
            "max_retries": 2,
            "default_headers": {
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "Books RAG",
            },
        }
        logger.info("Using OpenRouter dense embeddings model '%s'", self.embedding_model)
        return OpenAI(**common_options), async_openai_client or AsyncOpenAI(**common_options)


    @staticmethod
    def _validate_positive_int(value: int, name: str, maximum: Optional[int] = None) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        if maximum is not None and value > maximum:
            raise ValueError(f"{name} must not exceed {maximum}")


    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("Vector store is closed")


    def ensure_collection_exists(self) -> None:
        """Create the hybrid collection and remote payload indexes when absent."""
        self._assert_open()
        collections = self.client.get_collections().collections
        if any(collection.name == self.collection_name for collection in collections):
            return

        logger.info("Creating hybrid Qdrant collection '%s'", self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                self.DENSE_VECTOR_NAME: VectorParams(size=self.embedding_dim, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                self.SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False))
            },
        )
        self._create_payload_indexes()


    def _create_payload_indexes(self) -> None:
        """Create indexes only when Qdrant runs as a remote server."""
        if not self.target_location.startswith(("http://", "https://")):
            return

        for field_name, schema_type in (
            ("categories", PayloadSchemaType.KEYWORD),
            ("book_id", PayloadSchemaType.KEYWORD),
            ("author", PayloadSchemaType.KEYWORD),
            ("source_type", PayloadSchemaType.KEYWORD),
            ("contains_table", PayloadSchemaType.BOOL),
            ("doc_version", PayloadSchemaType.INTEGER),
            ("user_id", PayloadSchemaType.KEYWORD),
        ):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            except Exception as error:
                # Index creation is idempotent on recent Qdrant versions; a pre-existing
                # index should never stop an otherwise valid application startup.
                logger.warning("Could not create payload index '%s': %s", field_name, error)


    def _fetch_dense_batch(self, texts: list[str]) -> list[list[float]]:
        response = self.openai_client.embeddings.create(input=texts, model=self.embedding_model)
        return [item.embedding for item in response.data]


    async def _fetch_dense_batch_async(self, texts: list[str]) -> list[list[float]]:
        if self.async_openai_client is None:
            return await asyncio.to_thread(self._fetch_dense_batch, texts)
        response = await self.async_openai_client.embeddings.create(input=texts, model=self.embedding_model)
        return [item.embedding for item in response.data]


    def _validate_dense_embeddings(self, embeddings: list[list[float]], expected_count: int) -> None:
        if len(embeddings) != expected_count:
            raise RuntimeError(
                f"Embedding provider returned {len(embeddings)} vectors for {expected_count} input texts"
            )
        if any(len(vector) != self.embedding_dim for vector in embeddings):
            raise RuntimeError(
                f"Embedding dimension mismatch; collection expects {self.embedding_dim} dimensions"
            )


    def generate_dense_embeddings(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Generate dense vectors in bounded batches without silently dropping results."""
        self._assert_open()
        self._validate_positive_int(batch_size, "batch_size")
        cleaned_texts = self._validate_texts(texts)
        if not cleaned_texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            batch_embeddings = self._fetch_dense_batch(batch)
            self._validate_dense_embeddings(batch_embeddings, len(batch))
            embeddings.extend(batch_embeddings)
        return embeddings


    async def agenerate_dense_embeddings(
        self, texts: list[str], batch_size: int = 64
    ) -> list[list[float]]:
        """Asynchronously generate dense vectors while preserving input ordering."""
        self._assert_open()
        self._validate_positive_int(batch_size, "batch_size")
        cleaned_texts = self._validate_texts(texts)
        if not cleaned_texts:
            return []

        embeddings: list[list[float]] = []
        # Sequential batches deliberately bound requests and make provider rate limits predictable.
        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            batch_embeddings = await self._fetch_dense_batch_async(batch)
            self._validate_dense_embeddings(batch_embeddings, len(batch))
            embeddings.extend(batch_embeddings)
        return embeddings


    @staticmethod
    def _validate_texts(texts: list[str]) -> list[str]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")
        return [text.strip() for text in texts]


    def generate_sparse_embeddings(self, texts: list[str]) -> list[SparseVector]:
        """Generate local BM25 sparse vectors for non-empty text inputs."""
        self._assert_open()
        cleaned_texts = self._validate_texts(texts)
        if not cleaned_texts:
            return []
        sparse_results = list(self.sparse_model.embed(cleaned_texts))
        if len(sparse_results) != len(cleaned_texts):
            raise RuntimeError("Sparse embedding model returned an unexpected number of vectors")
        return [
            SparseVector(indices=item.indices.tolist(), values=item.values.tolist())
            for item in sparse_results
        ]


    async def agenerate_sparse_embeddings(self, texts: list[str]) -> list[SparseVector]:
        """Run the local CPU-bound sparse embedding model outside the event loop."""
        return await asyncio.to_thread(self.generate_sparse_embeddings, texts)


    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


    def _build_points(
        self,
        chunks: list[RAGChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
    ) -> list[PointStruct]:
        if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
            raise RuntimeError("Chunk and embedding counts must match before upserting")
        return [
            PointStruct(
                id=self._point_id(chunk.chunk_id),
                vector={self.DENSE_VECTOR_NAME: dense, self.SPARSE_VECTOR_NAME: sparse},
                payload={"page_content": chunk.page_content, **chunk.metadata, "chunk_id": chunk.chunk_id},
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]


    def _embed_batch(self, texts: list[str], batch_size: int) -> tuple[list[list[float]], list[SparseVector]]:
        """Overlap the remote dense request with local CPU sparse embedding work."""
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-embed") as executor:
            dense_future = executor.submit(self.generate_dense_embeddings, texts, batch_size)
            sparse_future = executor.submit(self.generate_sparse_embeddings, texts)
            return dense_future.result(), sparse_future.result()


    def upsert_chunks(self, chunks: list[RAGChunk], batch_size: int = 64) -> int:
        """Synchronously embed and durably upsert chunks in bounded batches."""
        self._assert_open()
        self._validate_positive_int(batch_size, "batch_size")
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.page_content for chunk in batch]
            dense_vectors, sparse_vectors = self._embed_batch(texts, batch_size)
            points = self._build_points(batch, dense_vectors, sparse_vectors)
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
            logger.debug("Upserted chunks %d-%d of %d", start + 1, start + len(batch), len(chunks))
        return len(chunks)


    async def aupsert_chunks(self, chunks: list[RAGChunk], batch_size: int = 64) -> int:
        """Async equivalent of :meth:`upsert_chunks` for web ingestion workflows."""
        self._assert_open()
        self._validate_positive_int(batch_size, "batch_size")
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.page_content for chunk in batch]
            dense_vectors, sparse_vectors = await asyncio.gather(
                self.agenerate_dense_embeddings(texts, batch_size=batch_size),
                self.agenerate_sparse_embeddings(texts),
            )
            points = self._build_points(batch, dense_vectors, sparse_vectors)
            await asyncio.to_thread(
                self.client.upsert,
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        return len(chunks)


    @staticmethod
    def _build_filter(category_filter: MetadataFilter, book_filter: MetadataFilter) -> Optional[Filter]:
        conditions: list[FieldCondition] = []
        for field_name, value in (("categories", category_filter), ("book_id", book_filter)):
            if not value:
                continue
            if isinstance(value, list):
                cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
                if not cleaned:
                    continue
                conditions.append(FieldCondition(key=field_name, match=MatchAny(any=cleaned)))
            elif isinstance(value, str) and value.strip():
                conditions.append(FieldCondition(key=field_name, match=MatchValue(value=value.strip())))
            else:
                raise ValueError(f"{field_name} filter must be a string or a list of strings")
        return Filter(must=conditions) if conditions else None


    def _query_points(
        self,
        dense_query: list[float],
        sparse_query: SparseVector,
        top_k: int,
        query_filter: Optional[Filter],
    ) -> list[RAGSearchResult]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_query, using=self.DENSE_VECTOR_NAME, limit=top_k * 2, filter=query_filter),
                models.Prefetch(query=sparse_query, using=self.SPARSE_VECTOR_NAME, limit=top_k * 2, filter=query_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
        )
        return [
            RAGSearchResult(
                score=float(point.score),
                chunk_id=str((point.payload or {}).get("chunk_id", point.id)),
                page_content=str((point.payload or {}).get("page_content", "")),
                metadata={key: value for key, value in (point.payload or {}).items() if key != "page_content"},
            )
            for point in response.points
        ]


    def search(
        self,
        query: str,
        top_k: int = 5,
        category_filter: MetadataFilter = None,
        book_filter: MetadataFilter = None,
    ) -> list[RAGSearchResult]:
        """Run hybrid dense + lexical search and fuse results with Qdrant RRF."""
        self._assert_open()
        self._validate_positive_int(top_k, "top_k", self._MAX_TOP_K)
        if not isinstance(query, str) or not query.strip():
            return []
        query = query.strip()
        dense_vectors, sparse_vectors = self._embed_batch([query], batch_size=1)
        dense_query, sparse_query = dense_vectors[0], sparse_vectors[0]
        return self._query_points(dense_query, sparse_query, top_k, self._build_filter(category_filter, book_filter))


    async def asearch(
        self,
        query: str,
        top_k: int = 5,
        category_filter: MetadataFilter = None,
        book_filter: MetadataFilter = None,
    ) -> list[RAGSearchResult]:
        """Non-blocking hybrid search for async API and agent request handlers."""
        self._assert_open()
        self._validate_positive_int(top_k, "top_k", self._MAX_TOP_K)
        if not isinstance(query, str) or not query.strip():
            return []
        query = query.strip()
        dense_vectors, sparse_vectors = await asyncio.gather(
            self.agenerate_dense_embeddings([query]),
            self.agenerate_sparse_embeddings([query]),
        )
        return await asyncio.to_thread(
            self._query_points,
            dense_vectors[0],
            sparse_vectors[0],
            top_k,
            self._build_filter(category_filter, book_filter),
        )


    def _query_sparse_points(
        self,
        sparse_query: SparseVector,
        top_k: int,
        query_filter: Optional[Filter],
    ) -> list[RAGSearchResult]:
        """Queries Qdrant using only the local BM25 sparse index."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_query,
            using=self.SPARSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=top_k,
        )
        return [
            RAGSearchResult(
                score=float(point.score),
                chunk_id=str((point.payload or {}).get("chunk_id", point.id)),
                page_content=str((point.payload or {}).get("page_content", "")),
                metadata={key: value for key, value in (point.payload or {}).items() if key != "page_content"},
            )
            for point in response.points
        ]


    def search_keyword(
        self,
        query: str,
        top_k: int = 5,
        book_filter: MetadataFilter = None,
        category_filter: MetadataFilter = None,
    ) -> list[RAGSearchResult]:
        """
        Direct lexical/BM25 search using local sparse embeddings.
        Runs purely on local CPU and Qdrant ($0.00 cloud API cost, sub-40ms execution).
        """
        self._assert_open()
        self._validate_positive_int(top_k, "top_k", self._MAX_TOP_K)
        if not isinstance(query, str) or not query.strip():
            return []
        query = query.strip()
        sparse_vectors = self.generate_sparse_embeddings([query])
        if not sparse_vectors:
            return []
        return self._query_sparse_points(
            sparse_vectors[0],
            top_k,
            self._build_filter(category_filter, book_filter),
        )


    async def asearch_keyword(
        self,
        query: str,
        top_k: int = 5,
        book_filter: MetadataFilter = None,
        category_filter: MetadataFilter = None,
    ) -> list[RAGSearchResult]:
        """
        Asynchronous non-blocking lexical/BM25 search for FastAPI and LangGraph agents.
        """
        self._assert_open()
        self._validate_positive_int(top_k, "top_k", self._MAX_TOP_K)
        if not isinstance(query, str) or not query.strip():
            return []
        query = query.strip()
        sparse_vectors = await self.agenerate_sparse_embeddings([query])
        if not sparse_vectors:
            return []
        return await asyncio.to_thread(
            self._query_sparse_points,
            sparse_vectors[0],
            top_k,
            self._build_filter(category_filter, book_filter),
        )


    def close(self) -> None:
        """Close the Qdrant client. Calling this method more than once is safe."""
        if self._closed:
            return
        self._closed = True
        try:
            self.client.close()
        except Exception as error:
            logger.debug("Error while closing Qdrant client: %s", error)


    async def aclose(self) -> None:
        """Asynchronously release the blocking Qdrant client resources."""
        await asyncio.to_thread(self.close)


    def __enter__(self) -> "QdrantVectorStore":
        return self


    def __exit__(self, *_: object) -> None:
        self.close()


    async def __aenter__(self) -> "QdrantVectorStore":
        return self


    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


    def count(self) -> int:
        self._assert_open()
        return self.client.count(collection_name=self.collection_name).count


    def delete_collection(self) -> None:
        """Delete this collection. Intended for explicit administrative use only."""
        self._assert_open()
        self.client.delete_collection(collection_name=self.collection_name)
