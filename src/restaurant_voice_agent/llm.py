from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import cast, override

import ollama


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, object]


@dataclass
class Message:
    role: MessageRole
    content: str
    tool_call_id: str | None = None  # set when role is TOOL, links back to the ToolCall.id it answers
    tool_call: ToolCall | None = None  # set when role is ASSISTANT and this turn is a tool request


@dataclass
class LLMResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def is_tool_call(self) -> bool:
        return len(self.tool_calls) > 0


class LLMAdapter(ABC):
    @abstractmethod
    def respond(self,
        history: list[Message],
        tools: list[dict[str, object]],
        system: str
    ) -> Iterator[LLMResponse]:
        ...


class LLMOllama(LLMAdapter):
    def __init__(self, model: str = "llama3.2"):
        self.model: str = model

    @override
    def respond(
        self,
        history: list[Message],
        tools: list[dict[str, object]],
        system: str
    ) -> Iterator[LLMResponse]:
        messages = [ollama.Message(role="system", content=system)]
        messages.extend(self._to_ollama_message(message) for message in history)
        ollama_tools = [self._to_ollama_tool(tool) for tool in tools]

        for chunk in ollama.chat( # pyright: ignore[reportUnknownMemberType]
            model=self.model,
            messages=messages,
            tools=ollama_tools,
            stream=True
        ):
            message = chunk.message
            if message.tool_calls:
                calls = [
                    ToolCall(
                        id=call.function.name,
                        name=call.function.name,
                        arguments=dict(call.function.arguments)
                    )
                    for call in message.tool_calls
                ]
                yield LLMResponse(tool_calls=calls)
                return

            if message.content:
                yield LLMResponse(text=message.content)

    @staticmethod
    def _to_ollama_tool(tool: dict[str, object]) -> ollama.Tool:
        parameters = ollama.Tool.Function.Parameters.model_validate(tool["parameters"])
        function = ollama.Tool.Function(
            name=cast(str, tool["name"]),
            description=cast(str, tool.get("description", "")),
            parameters=parameters,
        )
        return ollama.Tool(type="function", function=function)

    @staticmethod
    def _to_ollama_message(message: Message) -> ollama.Message:
        if message.role == MessageRole.TOOL:
            return ollama.Message(role="tool", content=message.content, tool_name=message.tool_call_id)

        if message.role == MessageRole.ASSISTANT and message.tool_call is not None:
            function = ollama.Message.ToolCall.Function(
                name=message.tool_call.name,
                arguments=message.tool_call.arguments,
            )
            return ollama.Message(role="assistant", content="", tool_calls=[ollama.Message.ToolCall(function=function)])

        return ollama.Message(role=message.role.value, content=message.content)
