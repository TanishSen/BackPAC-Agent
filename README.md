# BackPAC-Agent

[![CI](https://github.com/TanishSen/BackPAC-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/TanishSen/BackPAC-Agent/actions/workflows/ci.yml)

The voice agent behind **backPAC**, a travel planner you talk to. It joins a LiveKit room, listens, sends each request to the right specialist, searches, and answers out loud.

| Repository | What it holds |
|---|---|
| [BackPAC-Fe](https://github.com/TanishSen/BackPAC-Fe) | The Flutter app, and the overview of all three |
| [BackPAC-Backend](https://github.com/TanishSen/BackPAC-Backend) | Accounts, history, trip search and Premium |
| **BackPAC-Agent** (this one) | The voice pipeline and the LangGraph agents |

## How a turn works

```mermaid
flowchart LR
  A[Caller speaks] --> B[Azure<br>speech to text]
  B --> C{Orchestrator}
  C -->|trains| D[Trains agent]
  C -->|flights| E[Flights agent]
  C -->|stays| F[Stays agent]
  D & E & F <--> G[(Trip search<br>BackPAC-Backend)]
  C & D & E & F --> H[ElevenLabs<br>voice]
  H --> I[Caller hears it]
```

- **Routing is a tool call.** The orchestrator calls `transfer_to_trains`, `transfer_to_flights` or `transfer_to_stays`, and the graph reads which one. There is no second model call and no text to parse.
- **Every turn starts at the orchestrator**, with the whole conversation, so "and somewhere to stay" goes to the right agent.
- **Nothing blocks the audio.** Every node and tool is async, because a blocked thread is heard as silence.
- **Conversations survive a restart** when a Postgres checkpointer is configured.
- **Errors are spoken, not thrown.** A failed search comes back as a sentence the agent can say, without internal details.

The brain in `src/bot/core` has no voice code in it, so you can work on it from a terminal.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and keys for Anthropic, LiveKit, ElevenLabs and Azure Speech.

```bash
cp .env.example .env   # fill it in
make install
make run               # the service, on :8080
```

| Command | What it does | Needs |
|---|---|---|
| `make brain` | Chat with the agents in the terminal | An Anthropic key |
| `make call` | Run a full voice call with no phone | Every key, and both services running |
| `make test` | Run the tests | Nothing: no keys, no network |

BackPAC-Backend starts a call with `POST /start`. Every route except the health check needs the shared service token.

## Read more

[AGENT_GUIDE.md](AGENT_GUIDE.md) covers the design, the rules that each cost a bug, and how to add a specialist.

MIT licensed, see [LICENSE](LICENSE).
