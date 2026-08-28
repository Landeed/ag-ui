"""cancel_execution(): a consumer that stops iterating run() must be able to
stop the background ADK execution instead of leaving it generating."""

import asyncio
from unittest.mock import patch

import pytest
from ag_ui.core import RunAgentInput, UserMessage
from google.adk.agents import LlmAgent
from google.adk.sessions import InMemorySessionService

from ag_ui_adk import ADKAgent, SessionManager

APP = "cancel_app"
USER = "user_1"
THREAD = "thread_cancel"


@pytest.fixture(autouse=True)
def _reset_default_manager():
    SessionManager.reset_instance()
    yield
    SessionManager.reset_instance()


def make_agent(**kwargs) -> ADKAgent:
    return ADKAgent(
        adk_agent=LlmAgent(name="cancel_agent", model="gemini-2.0-flash"),
        app_name=APP,
        user_id=USER,
        session_service=InMemorySessionService(),
        **kwargs,
    )


def run_input(message_id: str = "m1") -> RunAgentInput:
    return RunAgentInput(
        thread_id=THREAD,
        run_id=f"run_{message_id}",
        messages=[UserMessage(id=message_id, role="user", content="hello")],
        tools=[],
        context=[],
        state={},
        forwarded_props={},
    )


class SlowRunner:
    """Runner whose run_async blocks like a long model call.

    cleanup_seconds simulates ADK cleanup that keeps running (and absorbs a
    second cancel) after the CancelledError is delivered.
    """

    def __init__(self, cleanup_seconds: float = 0.0):
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.finished = asyncio.Event()
        self.cleanup_seconds = cleanup_seconds
        self.cancelled_at: float | None = None
        self.extra_cancels = 0

    async def run_async(self, **kwargs):
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled.set()
            self.cancelled_at = asyncio.get_running_loop().time()
            while self.cleanup_seconds:
                try:
                    await asyncio.sleep(self.cleanup_seconds)
                    break
                except asyncio.CancelledError:
                    self.extra_cancels += 1
                    continue
            raise
        self.finished.set()
        if False:
            yield


@pytest.mark.asyncio
async def test_consumer_cancel_leaves_execution_running_until_cancel_execution():
    agent = make_agent()
    runner = SlowRunner()
    inp = run_input()

    with patch.object(agent, "_create_runner", return_value=runner):

        async def consume():
            async for _ in agent.run(inp):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(runner.started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        await asyncio.sleep(0.05)
        assert not runner.cancelled.is_set(), "consumer cancellation alone must not touch the ADK task"
        exec_key = (THREAD, USER)
        execution = agent._active_executions.get(exec_key)
        assert execution is not None and not execution.task.done()

        assert await agent.cancel_execution(inp) is True
        await asyncio.wait_for(runner.cancelled.wait(), timeout=5)
        assert execution.task.done()
        assert exec_key not in agent._active_executions
        assert not runner.finished.is_set()

        assert await agent.cancel_execution(inp) is False


@pytest.mark.asyncio
async def test_cancel_execution_without_running_execution_is_noop():
    agent = make_agent()
    assert await agent.cancel_execution(run_input()) is False


@pytest.mark.asyncio
async def test_completed_run_is_deregistered_as_before():
    agent = make_agent()

    class EmptyRunner:
        async def run_async(self, **kwargs):
            return
            yield

    with patch.object(agent, "_create_runner", return_value=EmptyRunner()):
        events = [event async for event in agent.run(run_input())]

    assert events, "run produced no events"
    assert (THREAD, USER) not in agent._active_executions


@pytest.mark.asyncio
async def test_completed_run_is_deregistered_even_if_runner_close_is_still_pending():
    """The producer's end-of-events signal arrives before its task finishes
    cleanup (Runner.close awaits); the finally must still deregister it, or
    every completed thread leaks an entry until max_concurrent is hit."""
    agent = make_agent()
    release_close = asyncio.Event()
    closed = asyncio.Event()

    class SlowCloseRunner:
        async def run_async(self, **kwargs):
            return
            yield

        async def close(self):
            await release_close.wait()
            closed.set()

    with patch.object(agent, "_create_runner", return_value=SlowCloseRunner()):
        async for _ in agent.run(run_input()):
            pass

    assert (THREAD, USER) not in agent._active_executions, "entry leaked while close() was pending"
    release_close.set()
    await asyncio.wait_for(closed.wait(), timeout=2)


@pytest.mark.asyncio
async def test_execution_timeout_cancels_background_task():
    agent = make_agent(execution_timeout_seconds=0)
    runner = SlowRunner()
    cancelled_before_error = None

    with patch.object(agent, "_create_runner", return_value=runner):
        async for event in agent.run(run_input()):
            if getattr(event, "code", None) == "EXECUTION_TIMEOUT":
                cancelled_before_error = runner.cancelled.is_set()

    assert cancelled_before_error is True, "RUN_ERROR yielded before the ADK task was cancelled"
    assert (THREAD, USER) not in agent._active_executions


@pytest.mark.asyncio
async def test_cancel_execution_respects_a_callers_timeout():
    """A cleanup that absorbs cancels must not turn the caller's bound into a
    no-op: the caller's timeout has to surface as TimeoutError."""
    agent = make_agent()
    runner = SlowRunner(cleanup_seconds=0.3)
    inp = run_input()

    with patch.object(agent, "_create_runner", return_value=runner):

        async def consume():
            async for _ in agent.run(inp):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(runner.started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await agent.cancel_execution(inp)
        assert loop.time() - started < 0.25

        # The execution is still registered (cancel was not confirmed) and
        # finishes on its own; it is then cleaned up like any orphan.
        execution = agent._active_executions.get((THREAD, USER))
        assert execution is not None
        await asyncio.wait({execution.task})
        assert runner.extra_cancels == 0, "caller's timeout was forwarded into the cleanup"
        assert await agent.cancel_execution(inp) is False
        assert (THREAD, USER) not in agent._active_executions


@pytest.mark.asyncio
async def test_execution_timeout_bound_holds_when_cleanup_absorbs_cancel():
    agent = make_agent(execution_timeout_seconds=0)
    agent._cancel_unwind_timeout = 0.05
    runner = SlowRunner(cleanup_seconds=0.3)

    loop = asyncio.get_running_loop()
    error_at = None
    with patch.object(agent, "_create_runner", return_value=runner):
        async for event in agent.run(run_input()):
            if getattr(event, "code", None) == "EXECUTION_TIMEOUT":
                error_at = loop.time()
    assert error_at is not None and runner.cancelled_at is not None
    assert error_at - runner.cancelled_at < 0.25, "RUN_ERROR waited for the whole cleanup"
    execution = agent._active_executions.get((THREAD, USER))
    assert execution is not None and not execution.task.done()
    assert execution.is_complete is False
    await asyncio.wait({execution.task})
    assert runner.extra_cancels == 0
    assert await agent.cancel_execution(run_input()) is False
    assert (THREAD, USER) not in agent._active_executions


@pytest.mark.asyncio
async def test_next_turn_after_bounded_cancel_completes_normally():
    """A leftover execution whose task ends cancelled must not surface its
    CancelledError as the next turn's error."""
    agent = make_agent()
    runner = SlowRunner(cleanup_seconds=0.3)

    class EmptyRunner:
        async def run_async(self, **kwargs):
            return
            yield

    with patch.object(agent, "_create_runner", side_effect=[runner, EmptyRunner()]):

        async def consume():
            async for _ in agent.run(run_input("m1")):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(runner.started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await agent.cancel_execution(run_input("m1"))
        leftover = agent._active_executions[(THREAD, USER)]
        assert not leftover.task.done()

        events = [event async for event in agent.run(run_input("m2"))]

    types = [type(e).__name__ for e in events]
    assert "RunStartedEvent" in types and "RunFinishedEvent" in types
    assert "RunErrorEvent" not in types
    assert leftover.task.cancelled()
    assert runner.extra_cancels == 0
    assert (THREAD, USER) not in agent._active_executions


@pytest.mark.asyncio
async def test_next_turn_rejected_if_previous_execution_never_stops():
    agent = make_agent()
    agent._cancel_unwind_timeout = 0.05
    runner = SlowRunner(cleanup_seconds=0.5)

    with patch.object(agent, "_create_runner", return_value=runner):

        async def consume():
            async for _ in agent.run(run_input("m1")):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(runner.started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await agent.cancel_execution(run_input("m1"))

        events = [event async for event in agent.run(run_input("m2"))]

    errors = [e for e in events if type(e).__name__ == "RunErrorEvent"]
    assert errors and "still stopping" in errors[0].message
    execution = agent._active_executions[(THREAD, USER)]
    await asyncio.wait({execution.task})


@pytest.mark.asyncio
async def test_cancel_execution_deregisters_an_orphan_that_finished_on_its_own():
    agent = make_agent()
    finished = asyncio.Event()

    started = asyncio.Event()

    class ShortRunner:
        async def run_async(self, **kwargs):
            started.set()
            await asyncio.sleep(0.1)
            finished.set()
            return
            yield

    inp = run_input()
    with patch.object(agent, "_create_runner", return_value=ShortRunner()):

        async def consume():
            async for _ in agent.run(inp):
                pass

        consumer = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), timeout=5)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        assert (THREAD, USER) in agent._active_executions
        execution = agent._active_executions[(THREAD, USER)]
        await asyncio.wait({execution.task})
        assert finished.is_set()

        assert await agent.cancel_execution(inp) is False
        assert (THREAD, USER) not in agent._active_executions
