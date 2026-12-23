"""The service refuses strangers: every call it starts costs money."""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main

TOKEN = {"X-Service-Token": "test-token"}
GUARDED = [
    ("POST", "/start"),
    ("POST", "/stop"),
    ("GET", "/sessions"),
    ("GET", "/greeting"),
    ("GET", "/voice-line.wav"),
    ("GET", "/welcome-lines"),
]


@pytest.fixture
def client(monkeypatch):
    async def call_that_lasts(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(main, "run_bot", call_that_lasts)
    with TestClient(main.app) as c:
        yield c


def test_health_is_open(client):
    assert client.get("/").json()["status"] == "running"


@pytest.mark.parametrize("method, path", GUARDED)
@pytest.mark.parametrize("headers", [{}, {"X-Service-Token": "wrong"}])
def test_everything_else_needs_the_token(client, method, path, headers):
    assert client.request(method, path, headers=headers).status_code == 401


def test_the_list_of_guarded_routes_is_complete():
    ours = {
        (method, route.path)
        for route in main.app.routes
        if getattr(route, "dependant", None)
        for method in route.methods
    }
    assert ours - {("GET", "/")} == set(GUARDED)


def start(client, session, room):
    body = {"sessionId": session, "roomName": room, "agentId": "trip-planner"}
    return client.post("/start", json=body, headers=TOKEN).status_code


def test_a_second_bot_replaces_the_first_in_the_same_room(client):
    assert start(client, "first", "goa") == 200
    assert start(client, "second", "goa") == 200
    assert client.get("/sessions", headers=TOKEN).json() == {"running": ["second"]}


def test_a_full_agent_turns_the_next_call_away(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_SESSIONS", 1)
    assert start(client, "first", "goa") == 200
    assert start(client, "second", "jaipur") == 503
