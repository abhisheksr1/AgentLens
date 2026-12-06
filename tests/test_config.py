"""Settings loading without a live Groq key."""

import pytest
from pydantic import SecretStr

from agentlens.config import ConfigurationError, Settings, load_settings


def test_default_model_and_secret_are_not_exposed(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-secret")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    settings = load_settings()

    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.groq_api_key.get_secret_value() == "gsk-test-secret"
    assert "gsk-test-secret" not in repr(settings)


def test_model_can_be_overridden(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-secret")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    settings = load_settings()

    assert settings.groq_model == "openai/gpt-oss-120b"


def test_blank_model_falls_back_to_default() -> None:
    settings = Settings(groq_api_key=SecretStr("gsk-test-secret"), groq_model="  ")

    assert settings.groq_model == "openai/gpt-oss-20b"


def test_missing_api_key_raises_configuration_error(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_settings()


def test_empty_api_key_raises_configuration_error(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "   ")

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_settings()


def test_dotenv_file_is_loaded(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    (tmp_path / ".env").write_text(
        "GROQ_API_KEY=gsk-from-file\nGROQ_MODEL=openai/gpt-oss-120b\n",
        encoding="utf-8",
    )

    settings = load_settings()

    assert settings.groq_api_key.get_secret_value() == "gsk-from-file"
    assert settings.groq_model == "openai/gpt-oss-120b"
