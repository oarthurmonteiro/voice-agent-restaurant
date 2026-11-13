from collections.abc import Callable
from datetime import datetime, time
from unittest.mock import patch

import pytest

from restaurant_voice_agent import tools


def test_tool_to_schema() -> None:
    """Test that Tool.to_schema returns the correct dictionary structure."""
    def dummy_func(x: int) -> str:
        """A dummy function."""
        return str(x)

    t = tools.Tool(
        name="dummy_func",
        description="A dummy function.",
        parameters={"properties": {"x": {"type": "integer"}}},
        handler=dummy_func,
    )

    schema = t.to_schema()
    assert schema["name"] == "dummy_func"
    assert schema["description"] == "A dummy function."
    assert "parameters" in schema


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (lambda: "hello", "hello"),  # Case 1: Returns string directly
        (lambda: {"status": "ok"}, '{"status": "ok"}'),  # Case 2: Returns dict (JSON serialized)
        (lambda: 42, "42"),  # Case 3: Returns int (JSON serialized)
    ],
)
def test_tool_invoke_handling[**P, R](handler: Callable[P, R], expected: R) -> None:
    """Test that Tool.invoke handles various return types correctly."""
    tool_instance = tools.Tool(
        name="test_tool",
        description="A test tool",
        parameters={},
        handler=handler,
    )
    assert tool_instance.invoke() == expected

def test_tool_decorator_registration() -> None:
    """Test that the @tool decorator properly registers functions into TOOLS."""
    @tools.tool
    def sample_test_tool(name: str, count: int = 1) -> str:
        """Sample tool docstring for testing."""
        return f"{name}-{count}"

    assert "sample_test_tool" in tools.TOOLS
    registered_tool = tools.TOOLS["sample_test_tool"]

    assert registered_tool.description == "Sample tool docstring for testing."
    assert registered_tool.name == "sample_test_tool"
    # Verify Pydantic extracted parameters from type hints
    assert "name" in registered_tool.parameters["properties"]
    assert "count" in registered_tool.parameters["properties"]


def test_get_current_time() -> None:
    """Test that get_current_time returns a valid ISO string."""
    result = tools.get_current_time()
    # Will raise ValueError if it's not a valid ISO datetime format
    parsed_date = datetime.fromisoformat(result)
    assert parsed_date is not None


def test_get_opening_hours() -> None:
    """Test that get_opening_hours returns the expected schedule."""
    hours = tools.get_opening_hours()
    assert "monday" in hours
    assert isinstance(hours["monday"], tuple)
    assert hours["monday"] == (time(8), time(17))


@pytest.mark.parametrize(
    ("year", "month", "day", "hour", "expected_open"),
    [
        (2026, 6, 1, 10, True),   # June 1, 2026 (Monday) at 10:00 AM -> OPEN
        (2026, 6, 1, 20, False),  # June 1, 2026 (Monday) at 8:00 PM -> CLOSED
        (2026, 6, 6, 10, False),  # June 6, 2026 (Saturday) at 10:00 AM -> CLOSED (hours is None)
    ],
)
def test_is_open_now(year: int, month: int, day: int, hour: int, expected_open: bool) -> None:
    """Test is_open_now across different dates, days of the week, and hours."""
    with patch("restaurant_voice_agent.tools.datetime") as mock_datetime:
        mock_datetime.now.return_value = datetime(year, month, day, hour, 0, 0) # pyright: ignore[reportAny]

        result = tools.is_open_now()
        assert result["open"] is expected_open

        if not expected_open and day == 6:  # Saturday
            assert "closes_at" not in result or result.get("open") is False
