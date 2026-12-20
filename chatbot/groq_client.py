"""
chatbot/groq_client.py - LangChain ChatGroq integration for CovidCare.

Handles:
- Validating the Groq API key before initialization
- Initializing langchain_groq.ChatGroq securely from backend config
- Building LangChain message arrays (system prompt + optional history + user message)
- Generating full responses (/api/chat) and streaming chunks (/api/chat/stream)
- Translating provider/network/rate-limit errors into friendly messages
"""

from __future__ import annotations

import logging
from typing import Generator, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import Config

logger = logging.getLogger(__name__)


class ChatbotError(Exception):
    """Base error with a safe, user-friendly message and HTTP status code."""

    def __init__(
        self,
        message: str,
        code: str = "chatbot_error",
        status_code: int = 500,
    ) -> None:
        super().__init__(message)
        self.user_message = message
        self.code = code
        self.status_code = status_code


class MissingAPIKeyError(ChatbotError):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "Groq API key is not configured yet. Please open your .env file, "
                "set GROQ_API_KEY to your real key from console.groq.com, and restart CovidCare."
            ),
            code="missing_api_key",
            status_code=503,
        )


class InvalidAPIKeyError(ChatbotError):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "Your Groq API key appears to be invalid or expired. "
                "Please verify GROQ_API_KEY in your .env file and restart the app."
            ),
            code="invalid_api_key",
            status_code=401,
        )


class RateLimitError(ChatbotError):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "The AI service is temporarily busy (rate limit reached). "
                "Please wait a few seconds and try sending your question again."
            ),
            code="rate_limit",
            status_code=429,
        )


class NetworkError(ChatbotError):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "Unable to reach the Groq AI service. Please check your internet "
                "connection and try again."
            ),
            code="network_error",
            status_code=503,
        )


class ModelError(ChatbotError):
    def __init__(self, model_name: str) -> None:
        super().__init__(
            message=(
                f"The configured Groq model '{model_name}' is unavailable or unsupported. "
                "Please check GROQ_MODEL in your .env file (for example: openai/gpt-oss-120b)."
            ),
            code="model_error",
            status_code=502,
        )


class ProviderError(ChatbotError):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "Sorry, CovidCare could not generate a response right now. "
                "Please try again in a moment."
            ),
            code="provider_error",
            status_code=502,
        )


def _extract_chunk_text(chunk: object) -> str:
    """Safely extract text content from a LangChain AIMessageChunk."""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


class GroqChatbotClient:
    """Wrapper around LangChain's ChatGroq client with validation and error mapping."""

    def __init__(self, config: type[Config] = Config) -> None:
        self.config = config
        self._llm: Optional[ChatGroq] = None

    def is_configured(self) -> bool:
        """Return True if a non-placeholder GROQ_API_KEY is available."""
        return self.config.is_api_key_configured()

    def get_status(self) -> dict:
        """Return non-sensitive readiness details (never exposes the API key)."""
        configured = self.is_configured()
        return {
            "configured": configured,
            "model": self.config.GROQ_MODEL,
            "message": (
                "Groq API key detected and ready."
                if configured
                else "GROQ_API_KEY is missing or still set to a placeholder in .env."
            ),
        }

    def _get_llm(self) -> ChatGroq:
        """Lazily validate credentials and initialize ChatGroq."""
        if not self.is_configured():
            raise MissingAPIKeyError()

        if self._llm is None:
            self._llm = ChatGroq(
                api_key=self.config.GROQ_API_KEY,
                model=self.config.GROQ_MODEL,
                temperature=self.config.GROQ_TEMPERATURE,
                max_tokens=self.config.GROQ_MAX_TOKENS,
                timeout=self.config.REQUEST_TIMEOUT_SECONDS,
                max_retries=1,
                streaming=True,
            )
            logger.info("Initialized ChatGroq with model=%s", self.config.GROQ_MODEL)

        return self._llm

    @staticmethod
    def build_messages(
        system_prompt: str,
        user_message: str,
        history: Optional[List[BaseMessage]] = None,
    ) -> List[BaseMessage]:
        """
        Build the final ordered message list for LangChain ChatGroq:
        1. System prompt (CovidCare role + age mode + safety rules)
        2. Previous conversation history (only when memory is ON)
        3. Current user question
        """
        messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]
        if history:
            messages.extend(history)
        messages.append(HumanMessage(content=user_message))
        return messages

    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        history: Optional[List[BaseMessage]] = None,
    ) -> str:
        """Generate a complete (non-streaming) AI response via ChatGroq."""
        llm = self._get_llm()
        messages = self.build_messages(system_prompt, user_message, history)

        try:
            result = llm.invoke(messages)
            text = _extract_chunk_text(result).strip()
            if not text:
                raise ProviderError()
            return text
        except ChatbotError:
            raise
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def stream_response(
        self,
        system_prompt: str,
        user_message: str,
        history: Optional[List[BaseMessage]] = None,
    ) -> Generator[str, None, None]:
        """Stream AI response tokens from ChatGroq one chunk at a time."""
        llm = self._get_llm()
        messages = self.build_messages(system_prompt, user_message, history)

        try:
            emitted_any = False
            for chunk in llm.stream(messages):
                text = _extract_chunk_text(chunk)
                if text:
                    emitted_any = True
                    yield text

            if not emitted_any:
                raise ProviderError()
        except GeneratorExit:
            # Client disconnected early (e.g. clicked Stop or closed tab)
            logger.debug("Streaming generator closed by client.")
            raise
        except ChatbotError:
            raise
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def _translate_exception(self, exc: Exception) -> ChatbotError:
        """Map low-level Groq / httpx / LangChain exceptions to user-friendly errors."""
        exc_name = type(exc).__name__.lower()
        exc_text = str(exc).lower()
        status_code = getattr(exc, "status_code", None)

        # Log technical details server-side only (never expose to user)
        logger.warning(
            "Groq API call failed (%s, status=%s): %s",
            type(exc).__name__,
            status_code,
            exc,
        )

        if status_code == 401 or "authentication" in exc_name or "invalid api key" in exc_text or "api_key" in exc_text and "invalid" in exc_text:
            return InvalidAPIKeyError()

        if status_code == 429 or "ratelimit" in exc_name or "rate limit" in exc_text or "too many requests" in exc_text:
            return RateLimitError()

        if status_code == 404 or "model_not_found" in exc_text or ("model" in exc_text and ("decommissioned" in exc_text or "does not exist" in exc_text or "not found" in exc_text)):
            return ModelError(self.config.GROQ_MODEL)

        if any(
            keyword in exc_name or keyword in exc_text
            for keyword in (
                "connection",
                "connecterror",
                "timeout",
                "timed out",
                "network",
                "dns",
                "name resolution",
                "unreachable",
            )
        ):
            return NetworkError()

        return ProviderError()
