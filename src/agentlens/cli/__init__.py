"""Interactive terminal CLI."""

WELCOME = "Welcome to AgentLens. Type 'exit' to quit."
PROMPT = "> "


def run() -> None:
    """Print a welcome message, then echo input until the user types exit."""
    print(WELCOME)
    while True:
        try:
            line = input(PROMPT)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip().lower() == "exit":
            break
        print(line)
