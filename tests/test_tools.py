"""Search failures come back as something the agent can say out loud."""

import json

import httpx
import pytest

from src.bot.core import tools

TRIP = {"origin": "Delhi", "destination": "Jaipur", "depart_date": "2026-10-02"}


@pytest.fixture
def backend(monkeypatch):
    """Answer the tools' requests with `handler` instead of the network."""

    def _use(handler):
        real = httpx.AsyncClient
        monkeypatch.setattr(
            tools.httpx,
            "AsyncClient",
            lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
        )

    return _use


async def test_a_search_sends_the_trip_and_the_service_token(backend):
    seen = {}

    def handler(request):
        seen.update(
            path=request.url.path,
            token=request.headers["X-Service-Token"],
            body=json.loads(request.content),
        )
        return httpx.Response(200, json=[{"name": "Shatabdi"}])

    backend(handler)
    assert await tools.search_trains.ainvoke(TRIP) == [{"name": "Shatabdi"}]
    assert seen == {
        "path": "/api/v1/trips/search/trains",
        "token": "test-token",
        "body": {
            "origin": "Delhi",
            "destination": "Jaipur",
            "departDate": "2026-10-02",
            "passengers": 1,
        },
    }


async def test_an_unreachable_backend_does_not_leak_its_address(backend):
    def handler(request):
        raise httpx.ConnectError("no route to http://backend.test")

    backend(handler)
    [result] = await tools.search_flights.ainvoke(TRIP)
    assert result == {"error": "The search service could not be reached."}


async def test_a_server_error_keeps_its_details_out_of_the_reply(backend):
    backend(lambda r: httpx.Response(500, text="Traceback: secret internals"))
    [result] = await tools.search_flights.ainvoke(TRIP)
    assert result == {"error": "The search service is unavailable right now."}


async def test_a_bad_search_says_what_to_fix(backend):
    detail = [{"loc": ["body", "checkIn"], "msg": "date is in the past"}]
    backend(lambda r: httpx.Response(422, json={"detail": detail}))
    [result] = await tools.search_stays.ainvoke(
        {"destination": "Goa", "check_in": "2020-01-01", "check_out": "2020-01-02"}
    )
    assert result == {"error": "Invalid search: checkIn: date is in the past"}
