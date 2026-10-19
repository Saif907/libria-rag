from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ensure .env values are populated in os.environ for external SDKs like LangSmith
load_dotenv()


# =============================================================================
# Base Paths
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DEFAULT_QDRANT_PATH = str(BASE_DIR / "qdrant_storage")


# =============================================================================
# Application Settings
# =============================================================================

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


    # =========================================================================
    # Application Metadata
    # =========================================================================

    APP_NAME: str = "Libria"
    ENV: str = "development"
    API_PREFIX: str = "/api/v1"
    VERSION: str = "0.0.1"


    # =========================================================================
    # LLM Providers
    # =========================================================================

    # -------------------------------------------------------------------------
    # OpenAI
    # -------------------------------------------------------------------------

    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str | None = "gpt-5.4-nano"


    # -------------------------------------------------------------------------
    # Google Gemini
    # -------------------------------------------------------------------------

    GEMINI_BASE_URL: str = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    GEMINI_FREE_API_KEY: str | None = None
    GEMINI_PAID_API_KEY: str | None = None
    GEMINI_THINKING_MODEL: str | None = "gemini-3.8-flash"
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"


    # -------------------------------------------------------------------------
    # Google Cloud Platform
    # -------------------------------------------------------------------------

    GCP_PROJECT_ID: str | None = None
    GCP_LOCATION: str | None = None


    # -------------------------------------------------------------------------
    # OpenRouter
    # -------------------------------------------------------------------------

    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    OPENROUTER_API_KEY: str | None = None

    OPENROUTER_FREE_MODEL: str | None = "openrouter/free"

    OPENROUTER_PAID_MODEL: str | None = "deepseek/deepseek-v4.1-flash"

    OPENROUTER_THINKING_MODEL: str | None = "deepseek/deepseek-v4-pro-0813"

    OPENROUTER_RERANK_MODEL: str = (
        "voyageai/rerank-2.5-lite"
    )

    OPENROUTER_SEARCH_MODEL: str | None = (
        "perplexity/sonar"
    )


    # -------------------------------------------------------------------------
    # Groq
    # -------------------------------------------------------------------------

    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"

    GROQ_API_KEY: str | None = None

    GROQ_MODEL: str = "openai/gpt-oss-120b"


    # -------------------------------------------------------------------------
    # NVIDIA
    # -------------------------------------------------------------------------

    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"

    NVIDIA_API_KEY: str | None = None

    NVIDIA_MODEL: str = "nvidia/nemotron-3.5-lightning-30b-a3b"


    # =========================================================================
    # Vector Store & Embeddings
    # =========================================================================

    # -------------------------------------------------------------------------
    # Qdrant
    # -------------------------------------------------------------------------

    QDRANT_LOCATION: str = DEFAULT_QDRANT_PATH
    QDRANT_API_KEY: str | None = None


    # -------------------------------------------------------------------------
    # Embeddings
    # -------------------------------------------------------------------------

    OPENAI_EMBEDDING_MODEL: str = (
        "openai/text-embedding-3-small"
    )

    EMBEDDING_DIMENSION: int = 1536


    # -------------------------------------------------------------------------
    # Qdrant Collections
    # -------------------------------------------------------------------------
    # Collections are isolated boundaries for different types of data.
    # -------------------------------------------------------------------------

    QDRANT_BOOK_COLLECTION_NAME: str = Field(
        default="libria_books",
        description=(
            "Collection storing book chunks, hierarchy, and metadata"
        ),
    )

    QDRANT_PERSONAL_COLLECTION_NAME: str = Field(
        default="libria_personal",
        description=(
            "Collection storing user reflections and personal notes"
        ),
    )


    # -------------------------------------------------------------------------
    # Backward Compatibility
    # -------------------------------------------------------------------------

    QDRANT_COLLECTION_NAME: str = Field(
        default="libria_books",
        description=(
            "Backward-compatible alias pointing to the book collection"
        ),
    )


    # =========================================================================
    # Agent Configuration
    # =========================================================================

    # -------------------------------------------------------------------------
    # Agent Execution Limits
    # -------------------------------------------------------------------------

    MAX_AGENT_TOOL_CALLS: int = Field(
        default=4,
        ge=1,
        le=20,
        description=(
            "Maximum tool calls allowed per agent execution turn"
        ),
    )

    MAX_CONTEXT_TOKENS: int = Field(
        default=6000,
        ge=500,
        description=(
            "Upper token limit for total retrieved context "
            "supplied to the LLM"
        ),
    )

    MAX_ANSWER_TOKENS: int = Field(
        default=800,
        ge=50,
        description=(
            "Maximum generation token ceiling for agent answers"
        ),
    )


    # -------------------------------------------------------------------------
    # Progressive Context Token Budgets
    # -------------------------------------------------------------------------

    CONTEXT_BUDGET_NEIGHBOR: int = Field(
        default=1000,
        ge=100,
        description=(
            "Token limit for adjacent/surrounding passage retrieval"
        ),
    )

    CONTEXT_BUDGET_SECTION: int = Field(
        default=2500,
        ge=200,
        description=(
            "Token limit for section-level context retrieval"
        ),
    )

    CONTEXT_BUDGET_CHAPTER: int = Field(
        default=4000,
        ge=500,
        description=(
            "Token limit for chapter-level context retrieval"
        ),
    )

    CONTEXT_BUDGET_BOOK_SUMMARY: int = Field(
        default=1500,
        ge=100,
        description=(
            "Token limit for book-level synopsis/summary context"
        ),
    )


    # =========================================================================
    # Feature Flags
    # =========================================================================

    ALLOW_WEB_SEARCH: bool = Field(
        default=False,
        description=(
            "Master switch allowing the agent to invoke "
            "external web search"
        ),
    )

    ALLOW_PERSONAL_CONTEXT: bool = Field(
        default=False,
        description=(
            "Master switch allowing the agent to access "
            "personal user notes"
        ),
    )


    # =========================================================================
    # Provider Configuration
    # =========================================================================

    PERSONAL_STORE_PROVIDER: str = Field(
        default="disabled",
        description=(
            "Backend provider for personal context "
            "('disabled', 'firestore', 'postgres')"
        ),
    )

    WEB_SEARCH_PROVIDER: str = Field(
        default="disabled",
        description=(
            "Search provider implementation "
            "('disabled', 'tavily', 'openrouter')"
        ),
    )


    # =========================================================================
    # Supabase Cloud Storage
    # =========================================================================

    SUPABASE_URL: str | None = None

    SUPABASE_PUBLISHABLE_KEY: str | None = None

    SUPABASE_ANON_KEY: str | None = None

    SUPABASE_SERVICE_ROLE_KEY: str | None = None

    SUPABASE_BUCKET_NAME: str = Field(
        default="books",
        description=(
            "Private Supabase Storage bucket storing "
            "book entities and catalogs"
        ),
    )


    # =========================================================================
    # LangSmith / LangChain Observability
    # =========================================================================

    LANGCHAIN_API_KEY: str | None = None
    LANGCHAIN_TRACING_V2: str = "false"
    LANGCHAIN_PROJECT: str = "libria"


# =============================================================================
# Global Settings Instance
# =============================================================================

settings = Settings()