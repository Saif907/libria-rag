"""
Unified Multi-Provider Model Gateway for Libria RAG.

Features:
  - Role-based dispatch (FAST, THINKING, SYNTHESIS, RERANK).
  - Single-provider direct targeting via the `provider` parameter (e.g. provider="groq", provider="nvidia").
  - Automated cascading fallback with rate-limit (429) backoff.
  - Smart Google Gemini key failover (GEMINI_FREE_API_KEY -> GEMINI_PAID_API_KEY).
  - Async token streaming generator (`astream`) for interactive chat and reader AskPanel.
  - Pydantic structured output validation (`chat_structured`, `achat_structured`).
  - Voyage AI cross-encoder reranking with graceful hybrid fallback.
  - Built-in OpenTelemetry span tracing, token accounting, and cost tracking.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
import json
import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Type, TypeVar, Union

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.core.errors import LLMError
from app.core.telemetry.schemas import SpanStatus, SpanType
from app.core.telemetry.tracer import trace_span
from app.schemas.rag_schemas import RAGSearchResult

logger = logging.getLogger("model_gateway")

T = TypeVar("T", bound=BaseModel)


# =============================================================================
# Enums
# =============================================================================

class ModelProvider(StrEnum):
    """Supported OpenAI-compatible LLM providers."""
    GROQ = "groq"
    GOOGLE = "google"
    OPENROUTER = "openrouter"
    NVIDIA = "nvidia"
    OPENAI = "openai"


class ModelRole(StrEnum):
    """Execution role determining latency, reasoning depth, and cost profile."""
    FAST = "fast"            # Planner, query router, triage, context sufficiency (~100-300ms)
    THINKING = "thinking"    # Deep reasoning, multi-turn exploration, complex advice
    SYNTHESIS = "synthesis"  # Final response synthesis with grounded book citations
    RERANK = "rerank"        # Cross-encoder rescoring (Voyage AI)


# =============================================================================
# Provider Target Representation
# =============================================================================

@dataclass(frozen=True)
class ProviderTarget:
    """Represents a specific endpoint, model, and credential configuration."""
    provider: ModelProvider
    model: str
    base_url: str
    api_key: Optional[str]
    extra_headers: Dict[str, str] = field(default_factory=dict)
    description: str = ""


# =============================================================================
# Client Connection Pool
# =============================================================================

class ClientPool:
    """
    Thread-safe connection pool caching persistent OpenAI and AsyncOpenAI clients.
    Reuses persistent HTTP keep-alive connection pools for low latency.
    """

    def __init__(self) -> None:
        self._sync_clients: Dict[str, OpenAI] = {}
        self._async_clients: Dict[str, AsyncOpenAI] = {}
        self._http_timeout = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)

    def _get_key(self, base_url: str, api_key: str, headers: Dict[str, str]) -> str:
        headers_str = ",".join(f"{k}:{v}" for k, v in sorted(headers.items()))
        return f"{base_url}|{api_key}|{headers_str}"

    def get_sync_client(self, target: ProviderTarget) -> OpenAI:
        if not target.api_key:
            raise LLMError(f"Cannot initialize client: missing API key for provider {target.provider.value}")

        cache_key = self._get_key(target.base_url, target.api_key, target.extra_headers)
        if cache_key not in self._sync_clients:
            self._sync_clients[cache_key] = OpenAI(
                base_url=target.base_url,
                api_key=target.api_key,
                default_headers=target.extra_headers or None,
                timeout=self._http_timeout,
                max_retries=1,
            )
        return self._sync_clients[cache_key]

    def get_async_client(self, target: ProviderTarget) -> AsyncOpenAI:
        if not target.api_key:
            raise LLMError(f"Cannot initialize client: missing API key for provider {target.provider.value}")

        cache_key = self._get_key(target.base_url, target.api_key, target.extra_headers)
        if cache_key not in self._async_clients:
            self._async_clients[cache_key] = AsyncOpenAI(
                base_url=target.base_url,
                api_key=target.api_key,
                default_headers=target.extra_headers or None,
                timeout=self._http_timeout,
                max_retries=1,
            )
        return self._async_clients[cache_key]

    def close(self) -> None:
        """Close all cached sync clients."""
        for client in self._sync_clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._sync_clients.clear()

    async def aclose(self) -> None:
        """Close all cached async clients."""
        for client in self._async_clients.values():
            try:
                await client.close()
            except Exception:
                pass
        self._async_clients.clear()


# =============================================================================
# Core Model Gateway
# =============================================================================

class ModelGateway:
    """
    Production-grade Model Gateway for Libria RAG.

    Supports:
      - Automatic fallback across Groq, Google Gemini (Free -> Paid on 429), OpenRouter, NVIDIA.
      - Explicit single-provider targeting (`provider="groq"`, `provider="nvidia"`, etc.).
      - Synchronous (`chat`, `chat_structured`), Asynchronous (`achat`, `achat_structured`),
        and streaming (`astream`) execution modes.
      - Voyage AI cross-encoder reranking (`rerank`, `arerank`).
      - Full OpenTelemetry tracing integration.
    """

    def __init__(self, client_pool: Optional[ClientPool] = None) -> None:
        self.pool = client_pool or ClientPool()
        self._openrouter_headers = {
            "HTTP-Referer": "https://libria.app",
            "X-Title": "Libria Self-Development RAG",
        }

    # -------------------------------------------------------------------------
    # Target Resolution & Fallback Construction
    # -------------------------------------------------------------------------

    def _build_google_targets(
        self,
        model: Optional[str] = None,
        is_thinking: bool = False,
    ) -> List[ProviderTarget]:
        """Constructs Google Gemini targets with free-to-paid quota failover."""
        chosen_model = (
            model
            or (settings.GEMINI_THINKING_MODEL if is_thinking else settings.GEMINI_MODEL)
            or "gemini-3.1-flash-lite"
        )
        targets: List[ProviderTarget] = []

        # 1. Primary: Free API key (0 USD cost for dev/testing)
        if settings.GEMINI_FREE_API_KEY:
            targets.append(
                ProviderTarget(
                    provider=ModelProvider.GOOGLE,
                    model=chosen_model,
                    base_url=settings.GEMINI_BASE_URL,
                    api_key=settings.GEMINI_FREE_API_KEY,
                    description=f"Google Gemini Free ({chosen_model})",
                )
            )

        # 2. Backup: Paid API key (automatic 429 quota failover)
        if settings.GEMINI_PAID_API_KEY:
            targets.append(
                ProviderTarget(
                    provider=ModelProvider.GOOGLE,
                    model=chosen_model,
                    base_url=settings.GEMINI_BASE_URL,
                    api_key=settings.GEMINI_PAID_API_KEY,
                    description=f"Google Gemini Paid Failover ({chosen_model})",
                )
            )

        return targets

    def _resolve_targets(
        self,
        role: ModelRole = ModelRole.FAST,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
    ) -> List[ProviderTarget]:
        """
        Resolves the ordered chain of provider targets.
        If `provider` is explicitly specified, targets only that provider.
        Otherwise, builds an optimized multi-provider fallback chain based on `role`.
        """
        # Normalize provider string if provided
        target_provider: Optional[ModelProvider] = None
        if provider:
            try:
                target_provider = ModelProvider(str(provider).lower().strip())
            except ValueError:
                valid = [p.value for p in ModelProvider]
                raise ValueError(f"Unknown provider '{provider}'. Must be one of: {valid}")

        # ---------------------------------------------------------------------
        # Case A: Explicit Provider Override
        # ---------------------------------------------------------------------
        if target_provider:
            if target_provider == ModelProvider.GROQ:
                return [
                    ProviderTarget(
                        provider=ModelProvider.GROQ,
                        model=model or settings.GROQ_MODEL,
                        base_url=settings.GROQ_BASE_URL,
                        api_key=settings.GROQ_API_KEY,
                        description=f"Groq ({model or settings.GROQ_MODEL})",
                    )
                ]

            if target_provider == ModelProvider.GOOGLE:
                return self._build_google_targets(
                    model=model,
                    is_thinking=(role == ModelRole.THINKING),
                )

            if target_provider == ModelProvider.NVIDIA:
                return [
                    ProviderTarget(
                        provider=ModelProvider.NVIDIA,
                        model=model or settings.NVIDIA_MODEL,
                        base_url=settings.NVIDIA_BASE_URL,
                        api_key=settings.NVIDIA_API_KEY,
                        description=f"NVIDIA ({model or settings.NVIDIA_MODEL})",
                    )
                ]

            if target_provider == ModelProvider.OPENROUTER:
                openrouter_model = (
                    model
                    or (settings.OPENROUTER_THINKING_MODEL if role == ModelRole.THINKING else settings.OPENROUTER_PAID_MODEL)
                    or settings.OPENROUTER_FREE_MODEL
                    or "openrouter/free"
                )
                return [
                    ProviderTarget(
                        provider=ModelProvider.OPENROUTER,
                        model=openrouter_model,
                        base_url=settings.OPENROUTER_BASE_URL,
                        api_key=settings.OPENROUTER_API_KEY,
                        extra_headers=self._openrouter_headers,
                        description=f"OpenRouter ({openrouter_model})",
                    )
                ]

            if target_provider == ModelProvider.OPENAI:
                return [
                    ProviderTarget(
                        provider=ModelProvider.OPENAI,
                        model=model or settings.OPENAI_MODEL or "gpt-5.4-nano",
                        base_url="https://api.openai.com/v1",
                        api_key=settings.OPENAI_API_KEY,
                        description=f"OpenAI ({model or settings.OPENAI_MODEL})",
                    )
                ]

        # ---------------------------------------------------------------------
        # Case B: Role-Based Automatic Fallback Chains
        # ---------------------------------------------------------------------
        chain: List[ProviderTarget] = []

        if role == ModelRole.FAST:
            # 1. Primary: Groq (~150ms latency)
            if settings.GROQ_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.GROQ,
                        model=model or settings.GROQ_MODEL,
                        base_url=settings.GROQ_BASE_URL,
                        api_key=settings.GROQ_API_KEY,
                        description="Groq (Primary Fast)",
                    )
                )

            # 2. Fallback: Google Gemini Flash Lite (Free then Paid)
            chain.extend(self._build_google_targets(model=model, is_thinking=False))

            # 3. Final Fallback: OpenRouter (Free / Cheap tier)
            if settings.OPENROUTER_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.OPENROUTER,
                        model=model or settings.OPENROUTER_FREE_MODEL or "openrouter/free",
                        base_url=settings.OPENROUTER_BASE_URL,
                        api_key=settings.OPENROUTER_API_KEY,
                        extra_headers=self._openrouter_headers,
                        description="OpenRouter Free (Fallback Fast)",
                    )
                )

        elif role == ModelRole.THINKING:
            # 1. Primary: Google Gemini Thinking Model (Free then Paid on 429)
            chain.extend(self._build_google_targets(model=model, is_thinking=True))

            # 2. Fallback: OpenRouter DeepSeek Pro Thinking
            if settings.OPENROUTER_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.OPENROUTER,
                        model=model or settings.OPENROUTER_THINKING_MODEL or "deepseek/deepseek-v4-pro-0813",
                        base_url=settings.OPENROUTER_BASE_URL,
                        api_key=settings.OPENROUTER_API_KEY,
                        extra_headers=self._openrouter_headers,
                        description="OpenRouter DeepSeek Pro (Thinking Fallback)",
                    )
                )

            # 3. Final Fallback: NVIDIA Nemotron ($0 Free Tier)
            if settings.NVIDIA_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.NVIDIA,
                        model=model or settings.NVIDIA_MODEL,
                        base_url=settings.NVIDIA_BASE_URL,
                        api_key=settings.NVIDIA_API_KEY,
                        description="NVIDIA Nemotron (Free Tier Backup)",
                    )
                )

        elif role == ModelRole.SYNTHESIS:
            # 1. Primary: Google Gemini Flash Lite (Free then Paid)
            chain.extend(self._build_google_targets(model=model, is_thinking=False))

            # 2. Fallback: OpenRouter Paid / Flash
            if settings.OPENROUTER_API_KEY and settings.OPENROUTER_PAID_MODEL:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.OPENROUTER,
                        model=model or settings.OPENROUTER_PAID_MODEL,
                        base_url=settings.OPENROUTER_BASE_URL,
                        api_key=settings.OPENROUTER_API_KEY,
                        extra_headers=self._openrouter_headers,
                        description="OpenRouter Paid (Synthesis Fallback)",
                    )
                )

            # 3. Fallback: NVIDIA Nemotron ($0 Free Tier)
            if settings.NVIDIA_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.NVIDIA,
                        model=model or settings.NVIDIA_MODEL,
                        base_url=settings.NVIDIA_BASE_URL,
                        api_key=settings.NVIDIA_API_KEY,
                        description="NVIDIA Nemotron (Synthesis Backup)",
                    )
                )

            # 4. Final Fallback: Groq
            if settings.GROQ_API_KEY:
                chain.append(
                    ProviderTarget(
                        provider=ModelProvider.GROQ,
                        model=model or settings.GROQ_MODEL,
                        base_url=settings.GROQ_BASE_URL,
                        api_key=settings.GROQ_API_KEY,
                        description="Groq (Synthesis Safety Net)",
                    )
                )

        # Filter out targets with missing API keys
        valid_targets = [t for t in chain if t.api_key and t.api_key.strip()]
        if not valid_targets:
            raise LLMError(
                f"No configured API keys available for role '{role.value}' (provider='{provider or 'auto'}'). "
                "Check your environment credentials."
            )
        return valid_targets

    # -------------------------------------------------------------------------
    # Synchronous Chat Completion
    # -------------------------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        role: ModelRole = ModelRole.FAST,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 5000,
        **kwargs: Any,
    ) -> str:
        """Executes synchronous chat completion with cascading failover and tracing."""
        targets = self._resolve_targets(role=role, provider=provider, model=model)
        errors: List[str] = []

        with trace_span(f"llm_{role.value}", span_type=SpanType.LLM) as span:
            span.attributes["role"] = role.value
            span.attributes["requested_provider"] = str(provider) if provider else "auto"

            for target in targets:
                try:
                    logger.debug("Attempting chat with target: %s", target.description)
                    client = self.pool.get_sync_client(target)
                    response = client.chat.completions.create(
                        model=target.model, # type: ignore[arg-type]
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature, # type: ignore[arg-type]
                        max_tokens=max_tokens, # type: ignore[arg-type]
                        **kwargs, # type: ignore[arg-type]
                    )

                    content = response.choices[0].message.content or ""
                    usage = response.usage

                    # Record telemetry metrics on active span
                    span.provider = target.provider.value
                    span.model = target.model
                    if usage:
                        span.prompt_tokens = usage.prompt_tokens
                        span.completion_tokens = usage.completion_tokens
                        span.total_tokens = usage.total_tokens

                    return content

                except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as err:
                    err_msg = f"{target.description} failed: {type(err).__name__} - {err}"
                    logger.warning(err_msg)
                    errors.append(err_msg)
                    span.attributes[f"error_{target.provider.value}_{time.time()}"] = str(err)
                    continue
                except Exception as exc:
                    err_msg = f"{target.description} fatal error: {type(exc).__name__} - {exc}"
                    logger.error(err_msg)
                    errors.append(err_msg)
                    span.attributes[f"fatal_error_{target.provider.value}"] = str(exc)
                    continue

            span.status = SpanStatus.ERROR
            raise LLMError(f"All providers failed for role '{role.value}'. Details: {'; '.join(errors)}")

    # -------------------------------------------------------------------------
    # Asynchronous Chat Completion
    # -------------------------------------------------------------------------

    async def achat(
        self,
        messages: List[Dict[str, str]],
        role: ModelRole = ModelRole.FAST,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 5000,
        **kwargs: Any,
    ) -> str:
        """Executes non-blocking asynchronous chat completion with cascading failover and tracing."""
        targets = self._resolve_targets(role=role, provider=provider, model=model)
        errors: List[str] = []

        with trace_span(f"llm_{role.value}", span_type=SpanType.LLM) as span:
            span.attributes["role"] = role.value
            span.attributes["requested_provider"] = str(provider) if provider else "auto"

            for target in targets:
                try:
                    logger.debug("Attempting achat with target: %s", target.description)
                    client = self.pool.get_async_client(target)
                    response = await client.chat.completions.create(
                        model=target.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )

                    content = response.choices[0].message.content or ""
                    usage = response.usage

                    # Record telemetry metrics on active span
                    span.provider = target.provider.value
                    span.model = target.model
                    if usage:
                        span.prompt_tokens = usage.prompt_tokens
                        span.completion_tokens = usage.completion_tokens
                        span.total_tokens = usage.total_tokens

                    return content

                except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as err:
                    err_msg = f"{target.description} failed: {type(err).__name__} - {err}"
                    logger.warning(err_msg)
                    errors.append(err_msg)
                    span.attributes[f"error_{target.provider.value}_{time.time()}"] = str(err)
                    continue
                except Exception as exc:
                    err_msg = f"{target.description} fatal error: {type(exc).__name__} - {exc}"
                    logger.error(err_msg)
                    errors.append(err_msg)
                    span.attributes[f"fatal_error_{target.provider.value}"] = str(exc)
                    continue

            span.status = SpanStatus.ERROR
            raise LLMError(f"All providers failed for role '{role.value}'. Details: {'; '.join(errors)}")

    # -------------------------------------------------------------------------
    # Asynchronous Streaming
    # -------------------------------------------------------------------------

    async def astream(
        self,
        messages: List[Dict[str, str]],
        role: ModelRole = ModelRole.SYNTHESIS,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 5000,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """
        Asynchronous generator yielding streamed text tokens.
        If a provider fails during stream initialization, automatically falls back to the next target.
        """
        targets = self._resolve_targets(role=role, provider=provider, model=model)
        errors: List[str] = []

        with trace_span(f"llm_stream_{role.value}", span_type=SpanType.LLM) as span:
            span.attributes["role"] = role.value
            span.attributes["streaming"] = True

            for target in targets:
                try:
                    logger.debug("Attempting astream with target: %s", target.description)
                    client = self.pool.get_async_client(target)
                    stream = await client.chat.completions.create(
                        model=target.model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=True,
                        **kwargs,
                    )

                    span.provider = target.provider.value
                    span.model = target.model

                    token_count = 0
                    async for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta.content:
                            token_count += 1
                            yield chunk.choices[0].delta.content

                    span.completion_tokens = token_count
                    return

                except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as err:
                    err_msg = f"{target.description} stream initiation failed: {type(err).__name__} - {err}"
                    logger.warning(err_msg)
                    errors.append(err_msg)
                    span.attributes[f"error_{target.provider.value}_{time.time()}"] = str(err)
                    continue
                except Exception as exc:
                    err_msg = f"{target.description} stream error: {type(exc).__name__} - {exc}"
                    logger.error(err_msg)
                    errors.append(err_msg)
                    continue

            span.status = SpanStatus.ERROR
            raise LLMError(f"All streaming providers failed for role '{role.value}'. Details: {'; '.join(errors)}")

    # -------------------------------------------------------------------------
    # Structured Pydantic Output Generation
    # -------------------------------------------------------------------------

    def _parse_json_object(self, text: str) -> dict[str, Any]:
        """Robustly extracts and parses a JSON object from text, handling code fences and trailing characters."""
        cleaned = text.strip()
        # Check for ```json ... ``` code fence
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        candidate = fence_match.group(1).strip() if fence_match else cleaned

        # Find opening '{' and decode using JSONDecoder to gracefully ignore any trailing characters/braces
        start_idx = candidate.find("{")
        if start_idx != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(candidate[start_idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        # Fallback to direct json.loads
        result = json.loads(candidate)
        if isinstance(result, dict):
            return result
        raise ValueError(f"Expected JSON object, got {type(result).__name__}")

    def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        role: ModelRole = ModelRole.FAST,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 5000,
        **kwargs: Any,
    ) -> T:
        """Synchronously produces and validates a structured Pydantic object."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        system_instruction = (
            f"\nYou must output strictly valid JSON matching this schema:\n{schema_json}\n"
            "Return raw JSON only, with no commentary, preface, or conversational wrapper."
        )

        # Inject schema instruction into messages
        formatted_messages = list(messages)
        if formatted_messages and formatted_messages[0].get("role") == "system":
            formatted_messages[0] = {
                "role": "system",
                "content": formatted_messages[0]["content"] + "\n" + system_instruction,
            }
        else:
            formatted_messages.insert(0, {"role": "system", "content": system_instruction})

        raw_output = self.chat(
            messages=formatted_messages,
            role=role,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            **kwargs,
        )

        try:
            parsed_dict = self._parse_json_object(raw_output)
            return response_model.model_validate(parsed_dict)
        except (json.JSONDecodeError, ValidationError, ValueError) as val_err:
            logger.error("Structured output validation failed: %s | Raw text: %s", val_err, raw_output)
            raise LLMError(f"Model response failed schema validation for {response_model.__name__}: {val_err}")

    async def achat_structured(
        self,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        role: ModelRole = ModelRole.FAST,
        provider: Optional[Union[ModelProvider, str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 5000,
        **kwargs: Any,
    ) -> T:
        """Asynchronously produces and validates a structured Pydantic object."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        system_instruction = (
            f"\nYou must output strictly valid JSON matching this schema:\n{schema_json}\n"
            "Return raw JSON only, with no commentary, preface, or conversational wrapper."
        )

        formatted_messages = list(messages)
        if formatted_messages and formatted_messages[0].get("role") == "system":
            formatted_messages[0] = {
                "role": "system",
                "content": formatted_messages[0]["content"] + "\n" + system_instruction,
            }
        else:
            formatted_messages.insert(0, {"role": "system", "content": system_instruction})

        raw_output = await self.achat(
            messages=formatted_messages,
            role=role,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            **kwargs,
        )

        try:
            parsed_dict = self._parse_json_object(raw_output)
            return response_model.model_validate(parsed_dict)
        except (json.JSONDecodeError, ValidationError, ValueError) as val_err:
            logger.error("Async structured output validation failed: %s | Raw text: %s", val_err, raw_output)
            raise LLMError(f"Model response failed schema validation for {response_model.__name__}: {val_err}")

    # -------------------------------------------------------------------------
    # Voyage AI Cross-Encoder Reranking
    # -------------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: Optional[int] = None,
        model: Optional[str] = None,
    ) -> List[RAGSearchResult]:
        """
        Synchronously rescores hybrid retrieval candidates using Voyage AI cross-encoder.
        Gracefully falls back to original results on any API or network failure.
        """
        if not results or not query or not query.strip():
            return []

        target_top_n = top_n or len(results)
        rerank_model = model or settings.OPENROUTER_RERANK_MODEL
        api_key = settings.OPENROUTER_API_KEY

        if not api_key:
            logger.warning("OPENROUTER_API_KEY not set; skipping rerank and retaining hybrid search rank.")
            return results[:target_top_n]

        with trace_span("voyage_rerank", span_type=SpanType.RERANK, model=rerank_model, provider="openrouter") as span:
            span.attributes["candidate_count"] = len(results)
            span.attributes["query_length"] = len(query)

            documents = [r.page_content for r in results]
            url = f"{settings.OPENROUTER_BASE_URL.rstrip('/')}/rerank"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                **self._openrouter_headers,
            }
            payload = {
                "model": rerank_model,
                "query": query,
                "documents": documents,
                "top_n": target_top_n,
            }

            try:
                with httpx.Client(timeout=15.0) as client:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()

                # Support OpenRouter standard ('results') and Voyage native API ('data')
                ranked_items = data.get("data") or data.get("results") or []
                reranked_results: List[RAGSearchResult] = []

                for item in ranked_items:
                    idx = item["index"]
                    score = float(item["relevance_score"])
                    orig_result = results[idx]

                    updated_metadata = dict(orig_result.metadata)
                    updated_metadata["original_rrf_score"] = orig_result.score
                    updated_metadata["reranker_model"] = rerank_model

                    reranked_results.append(
                        RAGSearchResult(
                            score=score,
                            chunk_id=orig_result.chunk_id,
                            page_content=orig_result.page_content,
                            metadata=updated_metadata,
                        )
                    )

                if not reranked_results and results:
                    logger.warning(
                        "Reranker returned 0 items (response keys: %s); retaining hybrid search ranking.",
                        list(data.keys()) if isinstance(data, dict) else "non-dict",
                    )
                    return results[:target_top_n]

                reranked_results.sort(key=lambda x: x.score, reverse=True)
                return reranked_results[:target_top_n]

            except Exception as exc:
                logger.warning("Reranking failed (%s: %s); gracefully falling back to hybrid ranking.", type(exc).__name__, exc)
                span.status = SpanStatus.ERROR
                span.attributes["rerank_error"] = str(exc)
                return results[:target_top_n]

    async def arerank(
        self,
        query: str,
        results: List[RAGSearchResult],
        top_n: Optional[int] = None,
        model: Optional[str] = None,
    ) -> List[RAGSearchResult]:
        """
        Asynchronously rescores hybrid retrieval candidates using Voyage AI cross-encoder.
        Gracefully falls back to original results on any API or network failure.
        """
        if not results or not query or not query.strip():
            return []

        target_top_n = top_n or len(results)
        rerank_model = model or settings.OPENROUTER_RERANK_MODEL
        api_key = settings.OPENROUTER_API_KEY

        if not api_key:
            logger.warning("OPENROUTER_API_KEY not set; skipping async rerank and retaining hybrid search rank.")
            return results[:target_top_n]

        with trace_span("voyage_arerank", span_type=SpanType.RERANK, model=rerank_model, provider="openrouter") as span:
            span.attributes["candidate_count"] = len(results)
            span.attributes["query_length"] = len(query)

            documents = [r.page_content for r in results]
            url = f"{settings.OPENROUTER_BASE_URL.rstrip('/')}/rerank"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                **self._openrouter_headers,
            }
            payload = {
                "model": rerank_model,
                "query": query,
                "documents": documents,
                "top_n": target_top_n,
            }

            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()

                # Support OpenRouter standard ('results') and Voyage native API ('data')
                ranked_items = data.get("data") or data.get("results") or []
                reranked_results: List[RAGSearchResult] = []

                for item in ranked_items:
                    idx = item["index"]
                    score = float(item["relevance_score"])
                    orig_result = results[idx]

                    updated_metadata = dict(orig_result.metadata)
                    updated_metadata["original_rrf_score"] = orig_result.score
                    updated_metadata["reranker_model"] = rerank_model

                    reranked_results.append(
                        RAGSearchResult(
                            score=score,
                            chunk_id=orig_result.chunk_id,
                            page_content=orig_result.page_content,
                            metadata=updated_metadata,
                        )
                    )

                if not reranked_results and results:
                    logger.warning(
                        "Async reranker returned 0 items (response keys: %s); retaining hybrid search ranking.",
                        list(data.keys()) if isinstance(data, dict) else "non-dict",
                    )
                    return results[:target_top_n]

                reranked_results.sort(key=lambda x: x.score, reverse=True)
                return reranked_results[:target_top_n]

            except Exception as exc:
                logger.warning("Async reranking failed (%s: %s); gracefully falling back to hybrid ranking.", type(exc).__name__, exc)
                span.status = SpanStatus.ERROR
                span.attributes["rerank_error"] = str(exc)
                return results[:target_top_n]


# =============================================================================
# Global Gateway Singleton
# =============================================================================

gateway = ModelGateway()
