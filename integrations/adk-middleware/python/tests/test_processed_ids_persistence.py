"""Processed-message-id dedup must survive process restarts and LRU eviction.

The in-memory set alone let a re-POST after a pod restart (or on another
replica) re-execute an already-answered turn. Ids are now mirrored into
session.state and hydrated back on first use.
"""

import pytest
from unittest.mock import AsyncMock

from ag_ui.core import RunAgentInput, UserMessage
from ag_ui_adk import ADKAgent
from ag_ui_adk.session_manager import (
    MAX_PERSISTED_PROCESSED_MESSAGE_IDS,
    PROCESSED_MESSAGE_IDS_STATE_KEY,
    SessionManager,
)
from google.adk.agents import LlmAgent
from google.adk.sessions import InMemorySessionService

APP = "test_app"
USER = "test_user"
THREAD = "thread-1"


@pytest.fixture(autouse=True)
def reset_session_manager():
    SessionManager.reset_instance()
    yield
    SessionManager.reset_instance()


def make_agent(session_service):
    return ADKAgent(
        adk_agent=LlmAgent(name="dedup_agent", model="gemini-2.0-flash"),
        app_name=APP,
        user_id=USER,
        session_service=session_service,
    )


async def make_session(session_service):
    return await session_service.create_session(app_name=APP, user_id=USER, session_id=THREAD)


def seed_cache(agent, session_id):
    agent._session_lookup_cache[(THREAD, USER)] = (session_id, APP, USER)


def run_input(*message_ids):
    return RunAgentInput(
        thread_id=THREAD,
        run_id="run-1",
        state={},
        messages=[UserMessage(id=mid, role="user", content=f"msg {mid}") for mid in message_ids],
        tools=[],
        context=[],
        forwarded_props={},
    )


@pytest.mark.asyncio
async def test_processed_ids_survive_a_restart():
    svc = InMemorySessionService()
    session = await make_session(svc)

    agent1 = make_agent(svc)
    seed_cache(agent1, session.id)
    agent1._session_manager.mark_messages_processed(APP, THREAD, ["m1", "m2"])
    await agent1._persist_processed_message_ids(APP, THREAD, USER)

    stored = await svc.get_session(app_name=APP, user_id=USER, session_id=session.id)
    assert set(stored.state[PROCESSED_MESSAGE_IDS_STATE_KEY]) == {"m1", "m2"}

    # "Pod restart": fresh SessionManager, same durable session service.
    SessionManager.reset_instance()
    agent2 = make_agent(svc)
    seed_cache(agent2, session.id)
    assert agent2._session_manager.get_processed_message_ids(APP, THREAD) == set()

    unseen = await agent2._get_unseen_messages(run_input("m1", "m2", "m3"))
    assert [m.id for m in unseen] == ["m3"]


@pytest.mark.asyncio
async def test_processed_ids_survive_lru_eviction():
    svc = InMemorySessionService()
    session = await make_session(svc)
    agent = make_agent(svc)
    seed_cache(agent, session.id)
    sm = agent._session_manager

    sm.mark_messages_processed(APP, THREAD, ["m1"])
    await agent._persist_processed_message_ids(APP, THREAD, USER)
    sm._untrack_session(sm._make_session_key(APP, THREAD), USER)
    assert sm.get_processed_message_ids(APP, THREAD) == set()

    unseen = await agent._get_unseen_messages(run_input("m1", "m2"))
    assert [m.id for m in unseen] == ["m2"]


@pytest.mark.asyncio
async def test_persist_is_bounded_and_keeps_newest():
    svc = InMemorySessionService()
    session = await make_session(svc)
    agent = make_agent(svc)
    seed_cache(agent, session.id)

    ids = [f"m{i:05d}" for i in range(MAX_PERSISTED_PROCESSED_MESSAGE_IDS + 50)]
    agent._session_manager.mark_messages_processed(APP, THREAD, ids)
    await agent._persist_processed_message_ids(APP, THREAD, USER)

    stored = await svc.get_session(app_name=APP, user_id=USER, session_id=session.id)
    kept = stored.state[PROCESSED_MESSAGE_IDS_STATE_KEY]
    assert len(kept) == MAX_PERSISTED_PROCESSED_MESSAGE_IDS
    assert kept[-1] == ids[-1]
    assert ids[0] not in kept


@pytest.mark.asyncio
async def test_persist_only_writes_dirty_ids_once():
    svc = InMemorySessionService()
    session = await make_session(svc)
    agent = make_agent(svc)
    seed_cache(agent, session.id)
    sm = agent._session_manager
    sm.set_state_value = AsyncMock(return_value=True)

    sm.mark_messages_processed(APP, THREAD, ["m1"])
    await agent._persist_processed_message_ids(APP, THREAD, USER)
    await agent._persist_processed_message_ids(APP, THREAD, USER)
    assert sm.set_state_value.await_count == 1


@pytest.mark.asyncio
async def test_hydration_failure_fails_open_and_retries():
    svc = InMemorySessionService()
    session = await make_session(svc)
    agent = make_agent(svc)
    seed_cache(agent, session.id)
    sm = agent._session_manager
    original = sm.get_state_value
    sm.get_state_value = AsyncMock(side_effect=RuntimeError("db down"))

    unseen = await agent._get_unseen_messages(run_input("m1"))
    assert [m.id for m in unseen] == ["m1"]
    assert sm._make_session_key(APP, THREAD) not in sm._processed_ids_hydrated

    sm.get_state_value = original
    await sm.set_state_value(session.id, APP, USER, PROCESSED_MESSAGE_IDS_STATE_KEY, ["m1"])
    unseen = await agent._get_unseen_messages(run_input("m1", "m2"))
    assert [m.id for m in unseen] == ["m2"]
