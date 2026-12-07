"""Groq chat calls through LangChain."""

from collections.abc import Sequence
from typing import Protocol

import groq
from langchain_core.messages import AIMessage, BaseMessage
from langchain_groq import ChatGroq

from agentlens.config import Settings


class LLMError(Exception):
    """Raised when a model call fails."""


class ChatModel(Protocol):
    """The slice of a LangChain chat model this client uses."""

    def invoke(self, input: str | Sequence[BaseMessage]) -> object:
        """Return a message for one user input or a conversation."""


class ChatClient:
    """Send one question to Groq and return the reply text."""

    def __init__(self, settings: Settings, chat_model: ChatModel | None = None) -> None:
        self._model = chat_model or ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key.get_secret_value(),
        )

    def answer(self, question: str) -> str:
        """Return the model's text reply for `question`."""
        return _message_text(self._invoke(question))

    def respond(self, messages: Sequence[BaseMessage]) -> AIMessage:
        """Return the assistant message for an existing conversation."""
        message = self._invoke(list(messages))
        if isinstance(message, AIMessage):
            _message_text(message)
            return message
        return AIMessage(content=_message_text(message))

    def _invoke(self, model_input: str | Sequence[BaseMessage]) -> object:
        try:
            return self._model.invoke(model_input)
        except groq.GroqError as exc:
            raise LLMError(_public_message(exc)) from exc


def _public_message(exc: groq.GroqError) -> str:
    if isinstance(exc, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY."
    if isinstance(exc, groq.RateLimitError):
        return "Groq rate limit reached. Wait a moment and try again."
    if isinstance(exc, (groq.APIConnectionError, groq.APITimeoutError)):
        return "Could not reach the Groq API. Check your network and try again."
    return "The Groq API request failed."


def _message_text(message: object) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    raise LLMError("The Groq API returned a response without text.")
