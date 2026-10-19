# Application entrypoint placeholder.
"""
Libria RAG — FastAPI Application Entrypoint.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown event management."""
    logger.info("🚀 Starting Libria RAG Backend v%s (%s)", settings.VERSION, settings.ENV)
    logger.info("📡 Qdrant Location: %s", settings.QDRANT_LOCATION)
    logger.info("📦 Books Collection: %s", settings.QDRANT_BOOK_COLLECTION_NAME)
    yield
    logger.info("🛑 Shutting down Libria RAG Backend...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Agentic eBook Platform & RAG API",
    lifespan=lifespan,
)

# Configure Cross-Origin Resource Sharing (CORS) for Cloudflare Pages & local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://libria-3cn.pages.dev",
        "*",  # Permissive during active development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API v1 router
app.include_router(api_router, prefix=settings.API_PREFIX)


@app.get("/health", tags=["System"])
async def health_check():
    """Basic health check endpoint."""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.VERSION,
        "environment": settings.ENV,
    }
