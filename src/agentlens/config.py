"""Environment-based application settings."""

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


class ConfigurationError(Exception):
    """Raised when required settings are missing or invalid."""


class Settings(BaseSettings):
    """Settings loaded from the environment and an optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr = Field(min_length=1)
    groq_model: str = DEFAULT_GROQ_MODEL

    @field_validator("groq_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("groq_model", mode="before")
    @classmethod
    def _normalize_model(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or DEFAULT_GROQ_MODEL
        return value


def load_settings() -> Settings:
    """Load settings, or raise `ConfigurationError` with a key-free message."""
    try:
        return Settings()
    except ValidationError as exc:
        if any(error["loc"] == ("groq_api_key",) for error in exc.errors()):
            raise ConfigurationError(
                "GROQ_API_KEY is missing or empty. "
                "Set it in the environment or in a .env file."
            ) from exc
        raise ConfigurationError(
            "Invalid configuration. Check GROQ_API_KEY and GROQ_MODEL."
        ) from exc
