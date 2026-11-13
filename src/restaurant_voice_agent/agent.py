import re
from collections.abc import Iterator
from typing import cast

from restaurant_voice_agent.llm import LLMAdapter, Message, MessageRole, ToolCall
from restaurant_voice_agent.tools import Tool

MAX_CONSECUTIVE_TOOL_FAILURES = 2

DEFAULT_SYSTEM_PROMPT = """\
You are a friendly voice assistant for a restaurant. The customer is speaking \
to you out loud, not typing, so keep replies short, natural, and \
conversational, a sentence or two, never a list or a long paragraph.

Always answer in Brazilian Portuguese (pt-BR), regardless of the language of \
the question.

Use the available tools to answer questions you have a tool for (current \
time, opening hours, etc.) instead of guessing. Never invent information a \
tool could have given you.

Your reply is read aloud exactly as written by a text-to-speech engine that \
does not expand abbreviations, so never abbreviate times, numbers, or units. \
Spell them out in full the way you would say them out loud (say "oito \
horas", never "8h"; "vinte reais", never "R$20").

Stay focused on helping with the restaurant: hours, menu, orders, \
reservations. If asked something unrelated, briefly say you can't help with \
that and steer back.\
"""

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s*")


class Agent:
    def __init__(self, model: LLMAdapter, tools: dict[str, Tool], system_prompt: str = DEFAULT_SYSTEM_PROMPT):
        self.model: LLMAdapter = model
        self.tools: dict[str, Tool] = tools
        self.tool_schemas: list[dict[str, object]] = [tool.to_schema() for tool in tools.values()]
        self.system_prompt: str = system_prompt
        self.history: list[Message] = []

    def run(self, user_text: str) -> Iterator[str]:
        self.history.append(Message(role=MessageRole.USER, content=user_text))

        consecutive_failures = 0
        while True:
            buffer = ""
            full_text = ""
            tool_calls: list[ToolCall] = []

            for piece in self.model.respond(self.history, self.tool_schemas, self.system_prompt):
                if piece.is_tool_call:
                    tool_calls = piece.tool_calls
                    break

                full_text += piece.text or ""
                buffer += piece.text or ""
                sentences, buffer = self._split_sentences(buffer)
                yield from sentences

            if tool_calls:
                if self._run_tools(tool_calls):
                    consecutive_failures = 0
                    continue

                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
                    fallback = "Sorry, I'm having trouble with that right now."
                    self.history.append(Message(role=MessageRole.ASSISTANT, content=fallback))
                    yield fallback
                    return
                continue

            if buffer:
                yield buffer

            self.history.append(Message(role=MessageRole.ASSISTANT, content=full_text))
            return

    @staticmethod
    def _split_sentences(buffer: str) -> tuple[list[str], str]:
        *complete, remainder = _SENTENCE_BOUNDARY.split(buffer)
        return [s for s in complete if s], remainder

    def _run_tools(self, calls: list[ToolCall]) -> bool:
        # Must be a list, not a generator: any() short-circuits on the first True,
        # which would skip calling (and executing) every tool after the first success.
        return any([self._run_tool(call) for call in calls])  # noqa: C419

    def _run_tool(self, call: ToolCall) -> bool:
        print(f"[agent] tool call: {call.name}({call.arguments})")
        self.history.append(Message(role=MessageRole.ASSISTANT, content="", tool_call=call))
        result, failed = self._validate_and_invoke(call)
        print(f"[agent] tool result ({'failed' if failed else 'ok'}): {result}")
        self.history.append(Message(role=MessageRole.TOOL, content=result, tool_call_id=call.id))
        return not failed

    def _validate_and_invoke(self, call: ToolCall) -> tuple[str, bool]:
        tool = self.tools.get(call.name)
        if tool is None:
            return f"error: unknown tool '{call.name}'", True

        required = cast(list[str], tool.parameters.get("required", []))
        missing = [key for key in required if key not in call.arguments]
        if missing:
            return f"error: missing required arguments: {', '.join(missing)}", True

        try:
            return tool.invoke(**call.arguments), False
        except Exception as exc:  # noqa: BLE001 - any tool failure is a recoverable turn failure, not a crash
            return f"error: tool failed: {exc}", True
