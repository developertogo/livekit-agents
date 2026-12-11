# LiveKit Plugins PostHog

PostHog plugin for [LiveKit Agents](https://docs.livekit.io/agents/).

Provides AI observability (`$ai_generation`), voice latency waterfall telemetry (STT, TTS, EOU, interruptions, and session summaries), feature flags, privacy-safe caller identification, and HogQL Query API function tools.

## Installation

```bash
pip install "livekit-agents[posthog]"
```

Or install the plugin package directly:

```bash
pip install livekit-plugins-posthog
```

## Environment Variables

| Variable | Required | Description |
| --- | --- | --- |
| `POSTHOG_API_KEY` | For telemetry & flags | PostHog project API key (`phc_...`) |
| `POSTHOG_HOST` | Optional | PostHog host (defaults to `https://us.i.posthog.com` for telemetry and `https://us.posthog.com` for Query API) |
| `POSTHOG_PROJECT_ID` | For Query API / replay links | Numeric PostHog project ID |
| `POSTHOG_PERSONAL_API_KEY` | For Query API tools | Personal API key (`phx_...`) with `query:read` scope |

## Quick Start

Attach `posthog.observe(...)` to an `AgentSession` to capture LLM/Realtime token usage, TTS/STT/EOU latencies, interruptions, and a `voice_session_completed` summary on session close/shutdown:

```python
from livekit.agents import Agent, AgentSession, JobContext
from livekit.plugins import posthog


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    session = AgentSession(...)
    observer = posthog.observe(
        session,
        job_ctx=ctx,
        distinct_id_strategy=posthog.DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY,
        redact_pii=True,
        sampling_rate=1.0,
    )

    # Optional: evaluate PostHog feature flags or prompt experiments
    instructions = observer.flags.get_prompt_variant(
        "voice-agent-system-prompt",
        fallback_prompt="You are a helpful voice assistant.",
    )

    await session.start(room=ctx.room, agent=Agent(instructions=instructions))
```

## Privacy-Safe Caller Identification

Person identification is **disabled by default** (`auto_identify=False`). When enabled, known PII keys (`email`, `full_name`, `ssn`, `address`, etc.) are blocked by default, phone/caller attributes are pseudonymized with SHA-256 (`hash_<sha256[:16]>`), and an explicit `identify_allowlist` can restrict which attributes are sent:

```python
posthog.observe(
    session,
    job_ctx=ctx,
    auto_identify=True,
    identify_allowlist=["subscription_tier", "language", "sip.phoneNumber"],
    hash_sensitive_keys=True,
)
```

## PostHog Query API Tools (HogQL)

Give an agent read-only access to your PostHog project via PostHog's official `/api/projects/{project_id}/query/` endpoint:

```python
async with posthog.PostHogQueryTools(livekit_room=ctx.room) as ph_tools:
    agent = Agent(
        instructions="You can answer analytics questions using PostHog tools.",
        tools=ph_tools.get_tools(),
    )
    await session.start(room=ctx.room, agent=agent)
```

## Preflight Diagnostics

Verify your PostHog configuration and connectivity before deploying:

```python
from livekit.plugins import posthog

print(posthog.doctor_json())
```
