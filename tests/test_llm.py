from typing import final
from unittest.mock import MagicMock, patch

from restaurant_voice_agent.llm import LLMOllama, Message, MessageRole, ToolCall


@final
class FakeFunctionCall:
    def __init__(self, name: str, arguments: dict[str, object]) -> None:
        self.name = name
        self.arguments = arguments


@final
class FakeToolCall:
    def __init__(self, name: str, arguments: dict[str, object]) -> None:
        self.function = FakeFunctionCall(name=name, arguments=arguments)


@final
class SimpleChunk:
    def __init__(self, content: str | None = None, tool_calls: list[FakeToolCall] | None = None) -> None:
        self.message = self
        self.content = content
        self.tool_calls = tool_calls

@patch("ollama.chat")
def test_llm_ollama_translates_tools_and_messages(mock_ollama_chat: MagicMock) -> None:
    """Test that LLMOllama correctly formats tools and history into Ollama's expected schema."""
    mock_ollama_chat.return_value = [SimpleChunk(content="Hello!")]

    adapter = LLMOllama(model="llama3.2")

    tools: list[dict[str, object]] = [{
        "name": "get_time",
        "description": "Gets current time",
        "parameters": {"type": "object", "properties": {}},
    }]
    history = [Message(role=MessageRole.USER, content="What time is it?")]

    _ = list(adapter.respond(history=history, tools=tools, system="You are a helpful assistant."))

    mock_ollama_chat.assert_called_once()

    call_kwargs = mock_ollama_chat.call_args.kwargs
    ollama_tool = call_kwargs["tools"][0]
    assert ollama_tool.type == "function"
    assert ollama_tool.function.name == "get_time"
    assert ollama_tool.function.description == "Gets current time"


@patch("ollama.chat")
def test_llm_ollama_maps_tool_call_response(mock_ollama_chat: MagicMock) -> None:
    """Test that a chunk reporting tool_calls is mapped to a single LLMResponse and stops streaming."""
    tool_call_chunk = SimpleChunk(tool_calls=[FakeToolCall(name="get_time", arguments={"tz": "UTC"})])
    trailing_chunk = SimpleChunk(content="should never be read")
    mock_ollama_chat.return_value = [tool_call_chunk, trailing_chunk]

    adapter = LLMOllama(model="llama3.2")
    responses = list(adapter.respond(history=[], tools=[], system="You are a helpful assistant."))

    # Only the tool-call chunk should be consumed; the generator must return right after it.
    assert len(responses) == 1
    response = responses[0]
    assert response.is_tool_call
    assert response.text is None
    assert len(response.tool_calls) == 1

    call = response.tool_calls[0]
    assert call.id == "get_time"
    assert call.name == "get_time"
    assert call.arguments == {"tz": "UTC"}


@patch("ollama.chat")
def test_llm_ollama_maps_tool_result_message(mock_ollama_chat: MagicMock) -> None:
    """Test that a TOOL role message in history is mapped to Ollama's tool-result message shape."""
    mock_ollama_chat.return_value = [SimpleChunk(content="ok")]

    adapter = LLMOllama(model="llama3.2")
    history = [Message(role=MessageRole.TOOL, content="pong", tool_call_id="call-1")]

    _ = list(adapter.respond(history=history, tools=[], system="You are a helpful assistant."))

    call_kwargs = mock_ollama_chat.call_args.kwargs
    tool_message = call_kwargs["messages"][1]
    assert tool_message.model_dump(exclude_none=True) == {"role": "tool", "content": "pong", "tool_name": "call-1"}


@patch("ollama.chat")
def test_llm_ollama_maps_assistant_tool_call_message(mock_ollama_chat: MagicMock) -> None:
    """Test that an ASSISTANT message carrying a tool_call is mapped to Ollama's tool-call request shape."""
    mock_ollama_chat.return_value = [SimpleChunk(content="ok")]

    adapter = LLMOllama(model="llama3.2")
    tool_call = ToolCall(id="call-1", name="get_time", arguments={"tz": "UTC"})
    history = [Message(role=MessageRole.ASSISTANT, content="", tool_call=tool_call)]

    _ = list(adapter.respond(history=history, tools=[], system="You are a helpful assistant."))

    call_kwargs = mock_ollama_chat.call_args.kwargs
    assistant_message = call_kwargs["messages"][1]
    assert assistant_message.model_dump(exclude_none=True) == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "get_time", "arguments": {"tz": "UTC"}}}],
    }
