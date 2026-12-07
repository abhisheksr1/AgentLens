"""LangGraph agent with a stand-in chat model. No network calls."""

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from agentlens.agent import Agent
from agentlens.config import Settings
from agentlens.llm import ChatClient, LLMError


class _Model:
    def __init__(self) -> None:
        self.seen: list[list[object]] = []
        self.error: Exception | None = None

    def invoke(self, messages: list[object]) -> AIMessage:
        self.seen.append(list(messages))
        if self.error is not None:
            raise self.error
        latest = messages[-1]
        assert isinstance(latest, HumanMessage)
        return AIMessage(content=f"reply:{latest.content}")


def _agent() -> tuple[Agent, _Model]:
    model = _Model()
    settings = Settings(
        groq_api_key=SecretStr("gsk-test-secret"),
        groq_model="openai/gpt-oss-20b",
    )
    return Agent(ChatClient(settings, chat_model=model)), model


def test_graph_runs_from_start_through_the_llm_node() -> None:
    agent, _model = _agent()
    drawable = agent._graph.get_graph()

    assert set(drawable.nodes) == {"__start__", "llm", "__end__"}
    assert {(edge.source, edge.target) for edge in drawable.edges} == {
        ("__start__", "llm"),
        ("llm", "__end__"),
    }


def test_send_returns_the_llm_reply_and_stores_both_messages() -> None:
    agent, model = _agent()

    assert agent.send("hello") == "reply:hello"

    assert [message.content for message in model.seen[0]] == ["hello"]
    assert [message.content for message in agent._messages] == [
        "hello",
        "reply:hello",
    ]


def test_later_turns_include_the_stored_conversation() -> None:
    agent, model = _agent()

    agent.send("one")
    assert agent.send("two") == "reply:two"

    assert [message.content for message in model.seen[1]] == [
        "one",
        "reply:one",
        "two",
    ]
    assert [message.content for message in agent._messages] == [
        "one",
        "reply:one",
        "two",
        "reply:two",
    ]


def test_failed_send_leaves_stored_history_unchanged() -> None:
    agent, model = _agent()
    agent.send("one")
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    model.error = groq.APITimeoutError(request)

    with pytest.raises(LLMError, match="network"):
        agent.send("two")

    assert [message.content for message in agent._messages] == [
        "one",
        "reply:one",
    ]
