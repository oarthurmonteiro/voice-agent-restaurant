from collections.abc import Iterator
from typing import Any, final, override

from restaurant_voice_agent.agent import Agent
from restaurant_voice_agent.llm import LLMAdapter, LLMResponse, Message, ToolCall
from restaurant_voice_agent.tools import Tool


@final
class MockLLMAdapter(LLMAdapter):
    """A deterministic mock adapter for testing the Agent orchestration loop."""
    def __init__(self, responses_sequence: list[list[LLMResponse]]):
        # A sequence of multi-turn/chunk responses
        self.responses_sequence = responses_sequence
        self.call_index = 0

    @override
    def respond(self, history: list[Message], tools: list[dict[str, Any]], system: str) -> Iterator[LLMResponse]:
        if self.call_index < len(self.responses_sequence):
            batch = self.responses_sequence[self.call_index]
            self.call_index += 1
            yield from batch


def test_agent_normal_text_conversation() -> None:
    """Test that the agent yields text responses from the LLM adapter."""
    mock_adapter = MockLLMAdapter([
        [LLMResponse(text="Olá! Como posso ajudar?")]
    ])

    agent = Agent(model=mock_adapter, tools={})
    outputs = list(agent.run("Oi"))

    assert outputs == ["Olá!", "Como posso ajudar?"]


def test_agent_tool_execution_flow() -> None:
    """Test that the agent intercepts a tool call, executes it, and feeds result back."""
    # Define a simple test tool
    dummy_tool = Tool(
        name="get_ping",
        description="Returns pong",
        parameters={},
        handler=lambda: "pong",
    )
    tools = {"get_ping": dummy_tool}

    # Sequence: 1. LLM requests tool call -> 2. LLM responds with final text after tool result
    mock_adapter = MockLLMAdapter([
        [LLMResponse(tool_calls=[ToolCall(id="1", name="get_ping", arguments={})])],
        [LLMResponse(text="O sistema respondeu pong.")]
    ])

    agent = Agent(model=mock_adapter, tools=tools)
    outputs = list(agent.run("Teste o sistema"))

    # Verify final response is yielded
    assert outputs == ["O sistema respondeu pong."]

    # Verify history recorded the user, assistant tool request, tool response, and final assistant reply
    assert len(agent.history) == 4
    assert agent.history[2].role == "tool"
    assert agent.history[2].content == "pong"


def test_agent_unknown_tool_call() -> None:
    """Test that calling an unregistered tool records an 'unknown tool' error instead of crashing."""
    mock_adapter = MockLLMAdapter([
        [LLMResponse(tool_calls=[ToolCall(id="1", name="ghost_tool", arguments={})])],
        [LLMResponse(text="Não consegui fazer isso.")],
    ])

    agent = Agent(model=mock_adapter, tools={})
    outputs = list(agent.run("Faça algo estranho"))

    assert outputs == ["Não consegui fazer isso."]
    assert agent.history[2].role == "tool"
    assert agent.history[2].content == "error: unknown tool 'ghost_tool'"


def test_agent_tool_call_missing_required_arguments() -> None:
    """Test that a tool call missing required arguments is rejected before the handler ever runs."""
    recorded_calls: list[dict[str, Any]] = []
    tool_with_required_arg = Tool(
        name="set_reservation",
        description="Books a table",
        parameters={"required": ["name"]},
        handler=lambda **kwargs: recorded_calls.append(kwargs) or "booked",
    )
    tools = {"set_reservation": tool_with_required_arg}

    mock_adapter = MockLLMAdapter([
        [LLMResponse(tool_calls=[ToolCall(id="1", name="set_reservation", arguments={})])],
        [LLMResponse(text="Preciso do seu nome.")],
    ])

    agent = Agent(model=mock_adapter, tools=tools)
    outputs = list(agent.run("Reserva uma mesa"))

    assert outputs == ["Preciso do seu nome."]
    assert agent.history[2].role == "tool"
    assert agent.history[2].content == "error: missing required arguments: name"
    assert recorded_calls == []  # handler must never be invoked when validation fails


def test_agent_yields_trailing_text_without_sentence_boundary() -> None:
    """Test that trailing text with no sentence-ending punctuation is still yielded as the final chunk."""
    mock_adapter = MockLLMAdapter([
        [LLMResponse(text="Pode deixar")]
    ])

    agent = Agent(model=mock_adapter, tools={})
    outputs = list(agent.run("Vai dar tudo certo?"))

    assert outputs == ["Pode deixar"]
    assert agent.history[-1].content == "Pode deixar"


def test_agent_consecutive_tool_failures_fallback() -> None:
    """Test that agent triggers fallback message after MAX_CONSECUTIVE_TOOL_FAILURES."""
    # Tool that always crashes
    broken_tool = Tool(
        name="broken_tool",
        description="Fails",
        parameters={},
        handler=lambda: (_ for _ in ()).throw(ValueError("db down")),
    )
    tools = {"broken_tool": broken_tool}

    # LLM keeps calling the broken tool
    mock_adapter = MockLLMAdapter([
        [LLMResponse(tool_calls=[ToolCall(id="1", name="broken_tool", arguments={})])],
        [LLMResponse(tool_calls=[ToolCall(id="2", name="broken_tool", arguments={})])],
    ])

    agent = Agent(model=mock_adapter, tools=tools)
    outputs = list(agent.run("Faça algo"))

    # Should hit max failures and yield fallback message
    assert len(outputs) == 1
    assert "trouble with that right now" in outputs[0]
