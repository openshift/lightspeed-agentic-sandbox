"""Sandbox event logging and core audit integration."""

import json

import pytest

from lightspeed_agent_core.execution_types import ToolCallEvent, ToolResultEvent
from lightspeed_agent_core.telemetry.audit import AuditLogger
from lightspeed_agentic.telemetry.logging import EventLogger


@pytest.mark.parametrize("trace_input", ['{"patch":"雪\\n"}', ""])
def test_trace_arguments_do_not_change_developer_logs(
    span_exporter, caplog, trace_input: str
) -> None:
    event = ToolCallEvent(
        name="apply_patch", input="legacy input", call_id="patch-1", trace_input=trace_input
    )
    al = AuditLogger(enabled=True)
    al.process_event(event)
    al.process_event(ToolResultEvent(output="done", call_id="patch-1"))
    with caplog.at_level("INFO", logger="lightspeed_agentic"):
        EventLogger("analysis").log(event)

    attrs = span_exporter.get_finished_spans()[0].attributes
    expected = json.loads(trace_input) if trace_input else {"content": ""}
    assert json.loads(attrs["gen_ai.tool.call.arguments"]) == expected
    assert caplog.messages == ["[provider:analysis] tool_use: apply_patch"]
    assert "legacy input" not in caplog.text
