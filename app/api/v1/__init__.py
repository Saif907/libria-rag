from fastapi import APIRouter

from app.api.v1.books import router as books_router
from app.api.v1.chat import router as chat_router
from app.api.v1.reading import router as reading_router

api_router = APIRouter()

api_router.include_router(books_router, prefix="/books", tags=["Books & Ingestion"])
api_router.include_router(chat_router, prefix="/chat", tags=["Chat & Agent"])
api_router.include_router(reading_router, prefix="/reading", tags=["Reading & Explanations"])
