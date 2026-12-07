"""Interactive terminal CLI."""

import sys

from agentlens.agent import Agent
from agentlens.config import ConfigurationError, load_settings
from agentlens.llm import ChatClient, LLMError

WELCOME = "Welcome to AgentLens. Type 'exit' to quit."
PROMPT = "> "


def run(agent: Agent | None = None) -> None:
    """Prompt for messages and print each graph reply until the user exits."""
    if agent is None:
        try:
            settings = load_settings()
        except ConfigurationError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        agent = Agent(ChatClient(settings))

    print(WELCOME)
    while True:
        try:
            line = input(PROMPT)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip().lower() == "exit":
            break
        if not line.strip():
            continue
        try:
            print(agent.send(line))
        except LLMError as exc:
            print(exc, file=sys.stderr)
