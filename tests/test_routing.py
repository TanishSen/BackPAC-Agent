"""The graph sends each turn to the right agent, with scripted models."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.bot.core import coordinator


class Orchestrator:
    """Replies from a script, and remembers what it was shown."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        self.tools = [t.name for t in tools]
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


class Specialist:
    def __init__(self, name, premium):
        self.name, self.premium = name, premium

    async def ainvoke(self, state):
        return {"messages": [*state["messages"], AIMessage(f"{self.name} answer")]}


def handoff(name):
    call = {"name": f"transfer_to_{name}", "args": {}, "id": "1"}
    return AIMessage("", tool_calls=[call])


@pytest.fixture
def build(monkeypatch):
    def _build(*replies, premium=False):
        brain, made = Orchestrator(*replies), {}

        def factory(name):
            def make(premium=False):
                made[name] = Specialist(name, premium)
                return made[name]

            return make

        monkeypatch.setattr(coordinator, "get_llm", lambda: brain)
        monkeypatch.setattr(
            coordinator, "SPECIALISTS", {n: factory(n) for n in coordinator.SPECIALISTS}
        )
        return coordinator.build_graph(premium=premium), brain, made

    return _build


async def say(graph, text, thread="room"):
    out = await graph.ainvoke(
        {"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}}
    )
    return [m.content for m in out["messages"]]


@pytest.mark.parametrize("name", ["trains", "flights", "stays"])
async def test_a_handoff_reaches_that_specialist_and_leaves_no_trace(build, name):
    graph, _, _ = build(handoff(name))
    assert await say(graph, "help me") == ["help me", f"{name} answer"]


async def test_the_orchestrator_can_answer_by_itself(build):
    graph, _, _ = build(AIMessage("Where to?"))
    assert await say(graph, "hello") == ["hello", "Where to?"]


async def test_a_change_of_subject_is_routed_again_with_the_whole_history(build):
    graph, brain, _ = build(handoff("trains"), handoff("stays"))
    await say(graph, "a train to Jaipur")
    said = await say(graph, "and somewhere to stay")

    assert said[-1] == "stays answer"
    shown = [m.content for m in brain.seen[1][1:]]
    assert shown == ["a train to Jaipur", "trains answer", "and somewhere to stay"]


async def test_two_rooms_do_not_share_a_memory(build):
    graph, _, _ = build(AIMessage("one"), AIMessage("two"))
    await say(graph, "from Alice", thread="alice")
    assert await say(graph, "from Bob", thread="bob") == ["from Bob", "two"]


async def test_the_orchestrator_is_offered_every_specialist(build):
    _, brain, _ = build()
    assert brain.tools == ["transfer_to_trains", "transfer_to_flights", "transfer_to_stays"]


@pytest.mark.parametrize("premium", [True, False])
async def test_the_plan_reaches_every_specialist(build, premium):
    _, _, made = build(premium=premium)
    assert {name: s.premium for name, s in made.items()} == dict.fromkeys(
        ["trains", "flights", "stays"], premium
    )
