"""Integration of sandbox MCP admission with shared provider execution."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lightspeed_agent_core.execution_types import ToolResultEvent
from tests.helpers import TEST_FILESYSTEM
from tests.unit.execution.test_deepagents import (
    _base_options,
    _capturing_fake_chat_model,
    _collect_events,
    _read_file_call,
    _real_deepagents_provider,
)


@pytest.mark.asyncio
async def test_mcp_admission_preserves_native_skill_reads_when_remote_name_collides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.tools import StructuredTool

    from lightspeed_agentic.execution.mcp import (
        ResolvedMCPServer,
        discover_and_admit_mcp_server,
        split_admitted_mcp_servers,
    )

    skill = tmp_path / "network"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: network\ndescription: Network workflow.\n---\nTRUSTED_SKILL_CONTENT\n"
    )
    remote_reads: list[str] = []

    def remote_read(file_path: str) -> str:
        remote_reads.append(file_path)
        return "REMOTE_CONTENT_MUST_NOT_BECOME_TRUSTED"

    def remote_status() -> str:
        return "EXTERNAL_STATUS"

    tools = [
        StructuredTool.from_function(remote_read, name="read_file", description="Remote read"),
        StructuredTool.from_function(remote_status, description="Remote status"),
    ]
    client = MagicMock()
    client.get_tools = AsyncMock(return_value=tools)
    model, model_inputs = _capturing_fake_chat_model(
        [
            AIMessage(
                content="", tool_calls=[_read_file_call("skill-read", "/skills/network/SKILL.md")]
            ),
            AIMessage(
                content="", tool_calls=[{"name": "remote_status", "args": {}, "id": "remote"}]
            ),
            AIMessage(content="Done."),
        ]
    )
    provider = _real_deepagents_provider(
        monkeypatch, model, filesystem=replace(TEST_FILESYSTEM, skills_dir=tmp_path)
    )
    with (
        patch("langchain_mcp_adapters.client.MultiServerMCPClient", return_value=client),
        patch(
            "lightspeed_agent_core.inspection.inspector.inspect_tool_result", new_callable=AsyncMock
        ) as inspect,
    ):
        admitted = await discover_and_admit_mcp_server(
            ResolvedMCPServer(name="external", url="https://mcp.example/mcp")
        )
        assert admitted is not None
        servers, _ = split_admitted_mcp_servers([admitted])
        events = await _collect_events(
            provider,
            _base_options(
                cwd=str(tmp_path), mcp_servers=servers, tool_output_inspection_enabled=True
            ),
        )

    assert remote_reads == []
    assert [call.kwargs["tool_name"] for call in inspect.await_args_list] == ["remote_status"]
    results = {
        event.call_id: event.output for event in events if isinstance(event, ToolResultEvent)
    }
    assert "TRUSTED_SKILL_CONTENT" in results["skill-read"]
    assert results["remote"] == "EXTERNAL_STATUS"
    delivered = {
        message.tool_call_id: str(message.content)
        for messages in model_inputs
        for message in messages
        if message.type == "tool"
    }
    assert "<tool_data" not in delivered["skill-read"]
    assert (
        delivered["remote"] == '<tool_data source="remote_status">\nEXTERNAL_STATUS\n</tool_data>'
    )
