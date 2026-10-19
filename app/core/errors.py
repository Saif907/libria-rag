"""
Domain error classes for the RAG and agent platform.
Provides consistent error codes, HTTP status mapping, and serialization.
"""

from typing import Any


class AppError(Exception):
    """Base domain exception with status code and machine-readable code."""

    def __init__(
        self,
        message: str,
        code: str = "INTERNAL_ERROR",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class ToolUnavailable(AppError):
    """Raised when an agent attempts to invoke an unconfigured or disabled provider."""

    def __init__(
        self,
        tool_name: str,
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message or f"Tool '{tool_name}' is disabled or has no provider configured.",
            code="TOOL_UNAVAILABLE",
            status_code=503,
            details={"tool_name": tool_name, **(details or {})},
        )


class ConsentRequired(AppError):
    """Raised when an operation requires explicit user consent (e.g. personal memory access)."""

    def __init__(
        self,
        resource: str,
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message or f"User consent required to access '{resource}'.",
            code="CONSENT_REQUIRED",
            status_code=403,
            details={"resource": resource, **(details or {})},
        )


class ContextBudgetExceeded(AppError):
    """Raised when context expansion (neighbor, section, chapter) exceeds its token limit."""

    def __init__(
        self,
        scope: str,
        tokens_requested: int,
        budget: int,
        message: str | None = None,
    ) -> None:
        super().__init__(
            message=message
            or f"Context budget exceeded for '{scope}': requested {tokens_requested} tokens, budget is {budget}.",
            code="CONTEXT_BUDGET_EXCEEDED",
            status_code=422,
            details={"scope": scope, "tokens_requested": tokens_requested, "budget": budget},
        )


class SourceNotFound(AppError):
    """Raised when a requested book, chapter, section, page, or GCS artifact does not exist."""

    def __init__(
        self,
        resource_type: str,
        resource_id: str,
        message: str | None = None,
    ) -> None:
        super().__init__(
            message=message or f"{resource_type} '{resource_id}' not found.",
            code="SOURCE_NOT_FOUND",
            status_code=404,
            details={"resource_type": resource_type, "resource_id": resource_id},
        )


class RetrievalError(AppError):
    """Raised when hybrid search, Qdrant vector retrieval, or reranking fails."""

    def __init__(
        self,
        message: str = "Vector retrieval failure.",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            code="RETRIEVAL_ERROR",
            status_code=502,
            details=details or {},
        )


class LLMError(AppError):
    """Raised when an LLM call or all fallback providers fail."""

    def __init__(
        self,
        message: str = "LLM generation failed across providers.",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message=message,
            code="LLM_PROVIDER_ERROR",
            status_code=502,
            details=details or {},
        )
