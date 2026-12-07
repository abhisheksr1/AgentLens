"""Single-node LangGraph workflow over the existing chat client."""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from agentlens.llm import ChatClient, _message_text


class AgentState(TypedDict):
    """Conversation carried through one graph run."""

    messages: Annotated[list[AnyMessage], add_messages]


class Agent:
    """Run each user message through a compiled start → llm → end graph."""

    def __init__(self, client: ChatClient) -> None:
        self._graph = _compile_graph(client)
        self._messages: list[AnyMessage] = []

    def send(self, text: str) -> str:
        """Run one user message and return the assistant's text.

        The stored history changes only after the graph run succeeds.
        """
        candidate = [*self._messages, HumanMessage(content=text)]
        result = self._graph.invoke({"messages": candidate})
        self._messages = list(result["messages"])
        return _message_text(self._messages[-1])


def _compile_graph(client: ChatClient) -> CompiledStateGraph:
    graph: StateGraph[AgentState] = StateGraph(AgentState)
    graph.add_node("llm", _llm_node(client))
    graph.add_edge(START, "llm")
    graph.add_edge("llm", END)
    return graph.compile()


def _llm_node(client: ChatClient):
    def llm(state: AgentState) -> dict[str, list[AIMessage]]:
        return {"messages": [client.respond(state["messages"])]}

    return llm
