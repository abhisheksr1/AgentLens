"""Chat client with a stand-in model. No network calls."""

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from agentlens.config import Settings
from agentlens.llm import ChatClient, LLMError


class _Message:
    def __init__(self, content: object) -> None:
        self.content = content


class _Model:
    def __init__(
        self,
        result: object | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.seen: list[object] = []

    def invoke(self, model_input: object) -> object:
        self.seen.append(model_input)
        if self.error is not None:
            raise self.error
        return self.result


def _response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code, request=request)


def _settings() -> Settings:
    return Settings(
        groq_api_key=SecretStr("gsk-test-secret"),
        groq_model="openai/gpt-oss-20b",
    )


def test_answer_returns_string_content() -> None:
    model = _Model(result=_Message("four"))
    client = ChatClient(_settings(), chat_model=model)

    assert client.answer("What is 2+2?") == "four"
    assert model.seen == ["What is 2+2?"]


def test_answer_joins_text_blocks() -> None:
    model = _Model(
        result=_Message(
            [{"type": "text", "text": "hello "}, "world", {"type": "other"}]
        )
    )
    client = ChatClient(_settings(), chat_model=model)

    assert client.answer("hi") == "hello world"


def test_answer_rejects_a_response_without_text() -> None:
    client = ChatClient(_settings(), chat_model=_Model(result=_Message(None)))

    with pytest.raises(LLMError, match="without text"):
        client.answer("hi")


def _groq_errors() -> list[tuple[groq.GroqError, str]]:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return [
        (
            groq.AuthenticationError(
                "bad key",
                response=_response(401),
                body=None,
            ),
            "API key",
        ),
        (
            groq.RateLimitError(
                "slow down",
                response=_response(429),
                body=None,
            ),
            "rate limit",
        ),
        (groq.APITimeoutError(request), "network"),
        (groq.APIConnectionError(request=request), "network"),
        (
            groq.InternalServerError(
                "down",
                response=_response(500),
                body=None,
            ),
            "request failed",
        ),
    ]


@pytest.mark.parametrize(("error", "match"), _groq_errors())
def test_groq_errors_become_llm_error(error: groq.GroqError, match: str) -> None:
    client = ChatClient(_settings(), chat_model=_Model(error=error))

    with pytest.raises(LLMError, match=match) as exc_info:
        client.answer("hi")

    assert "gsk-test-secret" not in str(exc_info.value)


def test_respond_invokes_with_the_message_list() -> None:
    reply = AIMessage(content="four")
    model = _Model(result=reply)
    client = ChatClient(_settings(), chat_model=model)
    messages = [HumanMessage(content="What is 2+2?")]

    assert client.respond(messages) is reply
    assert model.seen == [messages]


def test_respond_maps_groq_errors() -> None:
    error = groq.AuthenticationError(
        "bad key",
        response=_response(401),
        body=None,
    )
    client = ChatClient(_settings(), chat_model=_Model(error=error))

    with pytest.raises(LLMError, match="API key"):
        client.respond([HumanMessage(content="hi")])


def test_client_passes_settings_to_chat_groq(monkeypatch) -> None:
    created: dict[str, object] = {}

    class _ChatGroq:
        def __init__(self, **kwargs: object) -> None:
            created.update(kwargs)

        def invoke(self, question: str) -> _Message:
            return _Message(question)

    monkeypatch.setattr("agentlens.llm.ChatGroq", _ChatGroq)
    client = ChatClient(_settings())

    assert client.answer("ping") == "ping"
    assert created == {"model": "openai/gpt-oss-20b", "api_key": "gsk-test-secret"}
