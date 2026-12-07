"""CLI loop with a fake agent and scripted input."""

import pytest

from agentlens.cli import WELCOME, run
from agentlens.llm import LLMError


class _Agent:
    def __init__(
        self,
        replies: dict[str, str] | None = None,
        error: str | None = None,
    ) -> None:
        self.replies = replies or {}
        self.error = error
        self.messages: list[str] = []

    def send(self, text: str) -> str:
        self.messages.append(text)
        if self.error is not None:
            raise LLMError(self.error)
        return self.replies.get(text, "ok")


def _script(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> None:
    answers = iter(lines)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))


def test_prints_model_reply_and_exits(monkeypatch, capsys) -> None:
    agent = _Agent({"What is 2+2?": "4"})
    _script(monkeypatch, ["What is 2+2?", "exit"])

    run(agent)

    output = capsys.readouterr().out
    assert WELCOME in output
    assert "4" in output
    assert "What is 2+2?" not in output
    assert agent.messages == ["What is 2+2?"]


def test_blank_lines_are_not_sent(monkeypatch, capsys) -> None:
    agent = _Agent()
    _script(monkeypatch, ["", "   ", "hello", "EXIT"])

    run(agent)

    assert agent.messages == ["hello"]
    assert "ok" in capsys.readouterr().out


def test_api_error_is_printed_and_the_loop_continues(monkeypatch, capsys) -> None:
    agent = _Agent(error="The Groq API request failed.")
    _script(monkeypatch, ["hello", "exit"])

    run(agent)

    captured = capsys.readouterr()
    assert "The Groq API request failed." in captured.err
    assert WELCOME in captured.out


def test_eof_exits_cleanly(monkeypatch, capsys) -> None:
    def _eof(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)

    run(_Agent())

    captured = capsys.readouterr()
    assert WELCOME in captured.out
    assert captured.err == ""


def test_missing_configuration_exits(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        run()

    assert exc_info.value.code == 1
    assert "GROQ_API_KEY" in capsys.readouterr().err
