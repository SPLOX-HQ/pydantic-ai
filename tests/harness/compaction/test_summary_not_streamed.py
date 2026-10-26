"""A durable run's streamed summary is no part of the run's own stream."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip('dbos')
from dbos import DBOS, DBOSConfig

from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.durable_exec.dbos import DBOSDurability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import (
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    drain_summary_events,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


@pytest.mark.parametrize('nested', [False, True])
async def test_streamed_summary_stays_out_of_the_runs_stream(tmp_path: Path, nested: bool) -> None:
    seen: list[str] = []
    calls: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        summary = info.instructions is not None and 'summar' in info.instructions.lower()
        calls.append('summary' if summary else 'answer')
        yield 'SUMMARY-TEXT' if summary else 'the answer'

    async def handler(ctx: Any, events: Any) -> None:
        async for event in events:
            seen.append(repr(event))

    history: list[ModelMessage] = []
    for i in range(12):
        history += [
            ModelRequest(parts=[UserPromptPart(f'q{i} ' + 'word ' * 400)]),
            ModelResponse(parts=[TextPart(f'a{i} ' + 'word ' * 400)]),
        ]
    DBOS(
        config=DBOSConfig(
            name='summary-stream', system_database_url=f'sqlite:///{tmp_path}/d.sqlite', run_admin_server=False
        )
    )
    summarizing = SummarizingCompaction(keep_tokens=500, event_stream_handler=drain_summary_events)
    agent = Agent(
        FunctionModel(stream_function=stream),
        name='summary_stream',
        capabilities=[
            CompactionThreshold(tokens=2_000),
            FallbackCompaction(fallback_chain=[summarizing, SlidingWindowCompaction()]) if nested else summarizing,
            DBOSDurability(event_stream_handler=handler),
        ],
    )

    @DBOS.workflow()
    async def run() -> str:
        return (await agent.run('go', message_history=history)).output

    DBOS.launch()
    try:
        assert await run() == 'the answer'
    finally:
        DBOS.destroy()
    assert calls == ['summary', 'answer']
    text = [e for e in seen if 'PartStartEvent' in e or 'PartDeltaEvent' in e]
    assert text and not [e for e in text if 'SUMMARY-TEXT' in e]
