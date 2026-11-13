import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time
from typing import NotRequired, TypedDict, cast

from pydantic import TypeAdapter


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, object]  # JSON schema for the tool's arguments, provider-neutral
    handler: Callable[..., object]  # may return any JSON-friendly type, not just str

    def to_schema(self) -> dict[str, object]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def invoke(self, **kwargs: object) -> str:
        result = self.handler(**kwargs)
        return result if isinstance(result, str) else json.dumps(result, default=str)


TOOLS: dict[str, Tool] = {}


def tool[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Register a plain function as a Tool, deriving its schema from type hints."""
    signature = inspect.signature(func)
    properties: dict[str, object] = {}
    required: list[str] = []
    for name, param in signature.parameters.items():
        raw_annotation = cast(object, param.annotation)
        annotation = cast(type, raw_annotation) if raw_annotation is not inspect.Parameter.empty else str
        properties[name] = TypeAdapter(annotation).json_schema()

        raw_default = cast(object, param.default)
        if raw_default is inspect.Parameter.empty:
            required.append(name)

    parameters: dict[str, object] = {"type": "object", "properties": properties, "required": required}
    description = inspect.getdoc(func)
    assert description, "Docstring must not be empty"

    TOOLS[func.__name__] = Tool(
        name=func.__name__,
        description=description,
        parameters=parameters,
        handler=func,
    )
    return func


@tool
def get_current_time() -> str:
    """Get the current date and time, as an ISO 8601 string in UTC."""
    return datetime.now(UTC).isoformat()

@tool
def get_opening_hours() -> dict[str, tuple[time, time]]:
    """Get the hours that the establishment is opened, for every business day of the week."""
    return {
        day: (time(8), time(17))
        for day in ["monday", "tuesday", "wednesday", "thursday", "friday"]
    }

class IsOpen(TypedDict):
    open: bool
    opens_at: NotRequired[str]
    closes_at: NotRequired[str]

@tool
def is_open_now() -> IsOpen:
    """Check whether the establishment is open right now, using the current local date and time."""
    now = datetime.now()
    hours = get_opening_hours().get(now.strftime("%A").lower())

    if hours is None:
        return {"open": False}

    opens_at, closes_at = hours
    return {"open": opens_at <= now.time() < closes_at, "opens_at": str(opens_at), "closes_at": str(closes_at)}
