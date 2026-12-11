from __future__ import annotations

import asyncio
import json
import urllib.error
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import posthog as posthog_sdk
import pytest
from posthog.feature_flag_evaluations import FeatureFlagEvaluations

from livekit.agents import AgentSession, Plugin
from livekit.agents.llm import ChatContext
from livekit.agents.metrics import (
    EOUMetrics,
    InterruptionMetrics,
    LLMMetrics,
    RealtimeModelMetrics,
    STTMetrics,
    TTSMetrics,
)
from livekit.agents.metrics.base import Metadata
from livekit.agents.voice.events import CloseEvent, CloseReason, MetricsCollectedEvent
from livekit.plugins import posthog
from livekit.plugins.posthog._doctor import _check_endpoint_reachability

pytestmark = pytest.mark.plugin("posthog")


def test_posthog_plugin_registration() -> None:
    """Tests that PostHogPlugin is registered with the LiveKit plugin registry."""
    plugin_titles = [p.title for p in Plugin.registered_plugins]
    assert "livekit.plugins.posthog" in plugin_titles
    assert isinstance(posthog.__version__, str) and posthog.__version__

    # Verify public exports
    assert hasattr(posthog, "PostHogAgentObserver")
    assert hasattr(posthog, "PostHogQueryTools")
    assert hasattr(posthog, "PostHogFeatureFlags")
    assert hasattr(posthog, "observe")


def test_observer_missing_api_key_disables_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that missing POSTHOG_API_KEY leaves client disabled instead of using a mock key."""
    monkeypatch.delenv("POSTHOG_API_KEY", raising=False)
    observer = posthog.PostHogAgentObserver(session_id="session_no_key")
    assert observer.api_key is None
    assert observer.client is None
    assert observer.flags.client is None


def test_observer_llm_metrics_contract_c() -> None:
    """Tests PostHog AI Observability ($ai_generation) from real MetricsCollectedEvent(LLMMetrics)."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        host="https://app.posthog.com",
        session_id="session_test_123",
        project_id="12345",
        client=mock_client,
    )
    assert observer.client is mock_client
    assert observer.flags.client is mock_client

    llm_metrics = LLMMetrics(
        label="livekit.plugins.anthropic.LLM",
        request_id="req_llm_1",
        timestamp=1700000000.0,
        duration=0.45,
        ttft=0.18,
        cancelled=False,
        completion_tokens=32,
        prompt_tokens=150,
        prompt_cached_tokens=20,
        total_tokens=182,
        tokens_per_second=71.1,
        metadata=Metadata(model_name="claude-3-5-sonnet", model_provider="anthropic"),
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=llm_metrics))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["distinct_id"] == "session_test_123"
    assert call_args["event"] == "$ai_generation"
    props = call_args["properties"]
    assert props["$ai_trace_id"] == "req_llm_1"
    assert props["$ai_model"] == "claude-3-5-sonnet"
    assert props["$ai_provider"] == "anthropic"
    assert props["$ai_input_tokens"] == 150
    assert props["$ai_output_tokens"] == 32
    assert props["$ai_cache_read_input_tokens"] == 20
    assert props["$ai_time_to_first_token"] == 0.18
    assert props["cancelled"] is False


def test_observer_realtime_model_metrics() -> None:
    """Tests RealtimeModelMetrics dispatch into $ai_generation."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_rt_123",
        client=mock_client,
    )

    rt_metrics = RealtimeModelMetrics(
        label="livekit.plugins.openai.realtime",
        request_id="rt_req_1",
        timestamp=1700000000.0,
        duration=1.25,
        session_duration=45.0,
        ttft=0.22,
        cancelled=False,
        input_tokens=200,
        output_tokens=80,
        total_tokens=280,
        tokens_per_second=64.0,
        input_token_details=RealtimeModelMetrics.InputTokenDetails(
            audio_tokens=180, text_tokens=20
        ),
        output_token_details=RealtimeModelMetrics.OutputTokenDetails(
            audio_tokens=70, text_tokens=10
        ),
        metadata=Metadata(model_name="gpt-4o-realtime", model_provider="openai"),
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=rt_metrics))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "$ai_generation"
    props = call_args["properties"]
    assert props["$ai_model"] == "gpt-4o-realtime"
    assert props["$ai_provider"] == "openai"
    assert props["$ai_input_tokens"] == 200
    assert props["$ai_output_tokens"] == 80
    assert props["realtime"] is True
    assert props["session_duration"] == 45.0


def test_observer_interruption_metrics() -> None:
    """Tests conversational interruption event tracking with real InterruptionMetrics."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_test_123",
        client=mock_client,
    )

    interruption = InterruptionMetrics(
        timestamp=1700000000.0,
        total_duration=0.145,
        prediction_duration=0.042,
        detection_delay=0.085,
        num_interruptions=2,
        num_backchannels=1,
        num_requests=5,
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=interruption))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "voice_agent_interrupted"
    props = call_args["properties"]
    assert props["total_duration"] == 0.145
    assert props["detection_delay"] == 0.085
    assert props["num_interruptions"] == 2
    assert props["num_backchannels"] == 1


def test_observer_tts_latency_metrics() -> None:
    """Tests Text-to-Speech synthesis latency waterfall metrics with real TTSMetrics."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(session_id="session_test_123", client=mock_client)

    tts_metrics = TTSMetrics(
        label="livekit.plugins.elevenlabs.TTS",
        request_id="tts_req_1",
        timestamp=1700000000.0,
        ttfb=0.285,
        duration=0.940,
        audio_duration=3.8,
        cancelled=False,
        characters_count=124,
        streamed=True,
        metadata=Metadata(model_name="eleven_turbo_v2_5", model_provider="elevenlabs"),
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=tts_metrics))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "voice_agent_tts_latency"
    props = call_args["properties"]
    assert props["tts_ttfb"] == 0.285
    assert props["characters_count"] == 124
    assert props["tts_model"] == "eleven_turbo_v2_5"
    assert props["tts_provider"] == "elevenlabs"


def test_observer_stt_latency_metrics() -> None:
    """Tests Speech-to-Text transcription latency metrics with real STTMetrics."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(session_id="session_test_123", client=mock_client)

    stt_metrics = STTMetrics(
        label="livekit.plugins.deepgram.STT",
        request_id="stt_req_1",
        timestamp=1700000000.0,
        duration=0.312,
        audio_duration=2.400,
        streamed=True,
        metadata=Metadata(model_name="nova-3", model_provider="deepgram"),
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=stt_metrics))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "voice_agent_stt_latency"
    props = call_args["properties"]
    assert props["stt_duration"] == 0.312
    assert props["stt_model"] == "nova-3"
    assert props["stt_provider"] == "deepgram"


def test_observer_eou_latency_metrics() -> None:
    """Tests End-of-Utterance endpointing delay metrics with real EOUMetrics."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(session_id="session_test_123", client=mock_client)

    eou_metrics = EOUMetrics(
        timestamp=1700000000.0,
        end_of_utterance_delay=0.41,
        transcription_delay=0.19,
        on_user_turn_completed_delay=0.03,
    )

    observer.on_metrics_collected(MetricsCollectedEvent(metrics=eou_metrics))
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "voice_agent_endpointing_delay"
    assert call_args["properties"]["eou_delay"] == 0.41
    assert call_args["properties"]["transcription_delay"] == 0.19


def test_observer_session_replay_cross_linking() -> None:
    """Tests cross-linking LiveKit WebRTC audio room with PostHog Session Replay."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(
        host="https://us.i.posthog.com",
        session_id="session_replay_test",
        project_id="proj_888",
        client=mock_client,
    )

    replay_url = observer.link_session_replay(
        livekit_room="voice-room-1",
        participant_identity="agent-speaker",
    )
    assert replay_url == "https://us.posthog.com/project/proj_888/replay/session_replay_test"
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "$session_replay_link"
    assert call_args["properties"]["livekit_room"] == "voice-room-1"


@pytest.mark.asyncio
async def test_observer_lifecycle_shutdown_and_close() -> None:
    """Tests automatic flush registration on session close and job shutdown."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(session_id="session_lifecycle_test", client=mock_client)

    mock_session = MagicMock()
    mock_job_ctx = MagicMock()

    # Test attaching to session with job_ctx
    observer.attach_to_session(mock_session, job_ctx=mock_job_ctx)

    # Verify session event listeners
    registered_events = [call[0][0] for call in mock_session.on.call_args_list]
    assert "metrics_collected" in registered_events
    assert "close" in registered_events

    # Verify job shutdown callback registration
    assert mock_job_ctx.add_shutdown_callback.called
    assert mock_job_ctx.add_shutdown_callback.call_args[0][0] == observer.on_shutdown

    # Test on_session_close flushes client
    observer.on_session_close()
    assert mock_client.flush.called
    assert mock_client.flush.call_count == 1

    # Test on_shutdown flushes client
    await observer.on_shutdown(reason="worker_exit")
    assert mock_client.flush.call_count == 2


@pytest.mark.asyncio
async def test_observer_auto_emit_session_report() -> None:
    """Tests automatic generation and emission of voice_session_completed from SessionReport."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(session_id="session_report_test", client=mock_client)

    mock_session = MagicMock()
    mock_job_ctx = MagicMock()

    mock_report = MagicMock()
    mock_report.job_id = "job_abc123"
    mock_report.room = "room_test_live"
    mock_report.duration = 32.5
    mock_report.audio_duration = 32.5
    usage1 = MagicMock(input_tokens=120, output_tokens=40)
    usage2 = MagicMock(input_tokens=180, output_tokens=60)
    mock_report.model_usage = [usage1, usage2]
    chat_ctx = ChatContext()
    chat_ctx.add_message(role="user", content="Hi")
    chat_ctx.add_message(role="assistant", content="Hello!")
    chat_ctx.add_message(role="user", content="Check errors")
    chat_ctx.add_message(role="assistant", content="No errors found.")
    mock_report.chat_history = chat_ctx

    mock_job_ctx.make_session_report.return_value = mock_report

    observer.attach_to_session(mock_session, job_ctx=mock_job_ctx)

    # Trigger session close
    observer.on_session_close()

    assert mock_job_ctx.make_session_report.called
    assert mock_job_ctx.make_session_report.call_args[0][0] == mock_session

    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "voice_session_completed"
    props = call_args["properties"]
    assert props["$session_id"] == "session_report_test"
    assert props["total_tokens"] == 400
    assert props["input_tokens"] == 300
    assert props["output_tokens"] == 100
    assert props["duration"] == 32.5
    assert props["turns_count"] == 4
    assert props["job_id"] == "job_abc123"
    assert props["livekit_room"] == "room_test_live"

    # Ensure subsequent shutdown doesn't emit duplicate voice_session_completed
    capture_count_before = mock_client.capture.call_count
    await observer.on_shutdown(reason="job_finished")
    assert mock_client.capture.call_count == capture_count_before


def test_observer_distinct_id_strategies() -> None:
    """Tests various distinct_id resolution strategies."""
    mock_client = MagicMock()

    # 1. Explicit distinct_id
    obs_explicit = posthog.PostHogAgentObserver(distinct_id="usr_explicit_100", client=mock_client)
    assert obs_explicit.distinct_id == "usr_explicit_100"

    # 2. Participant identity strategy
    obs_participant = posthog.PostHogAgentObserver(
        distinct_id_strategy=posthog.DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY,
        client=mock_client,
    )
    mock_session = MagicMock()
    mock_job_ctx = MagicMock()
    remote_p = MagicMock(identity="sip_caller_5551234")
    mock_job_ctx.room.remote_participants = {"p1": remote_p}

    obs_participant.attach_to_session(mock_session, job_ctx=mock_job_ctx)
    assert obs_participant.distinct_id == "sip_caller_5551234"
    assert obs_participant.flags.default_distinct_id == "sip_caller_5551234"

    # Verify event capture uses resolved distinct_id
    llm_metrics = LLMMetrics(
        label="livekit.plugins.openai.LLM",
        request_id="req_distinct_1",
        timestamp=1700000000.0,
        duration=0.2,
        ttft=0.1,
        cancelled=False,
        completion_tokens=5,
        prompt_tokens=10,
        prompt_cached_tokens=0,
        total_tokens=15,
        tokens_per_second=25.0,
        metadata=Metadata(model_name="gpt-4o", model_provider="openai"),
    )
    obs_participant.on_metrics_collected(MetricsCollectedEvent(metrics=llm_metrics))
    assert mock_client.capture.called
    assert mock_client.capture.call_args[1]["distinct_id"] == "sip_caller_5551234"

    # 3. Room name strategy
    obs_room = posthog.PostHogAgentObserver(
        distinct_id_strategy=posthog.DISTINCT_ID_STRATEGY_ROOM_NAME,
        client=mock_client,
    )
    mock_job_ctx.room.name = "conf_room_omega"
    obs_room.attach_to_session(mock_session, job_ctx=mock_job_ctx)
    assert obs_room.distinct_id == "conf_room_omega"

    # 4. Participant metadata strategy (JSON dictionary)
    obs_meta = posthog.PostHogAgentObserver(
        distinct_id_strategy=posthog.DISTINCT_ID_STRATEGY_PARTICIPANT_METADATA,
        distinct_id_metadata_key="account_id",
        client=mock_client,
    )
    remote_meta_p = MagicMock(metadata='{"account_id": "acc_enterprise_99"}')
    mock_job_ctx.room.remote_participants = {"p2": remote_meta_p}
    obs_meta.attach_to_session(mock_session, job_ctx=mock_job_ctx)
    assert obs_meta.distinct_id == "acc_enterprise_99"

    # 5. Custom resolver callable
    obs_custom = posthog.PostHogAgentObserver(
        distinct_id_strategy=posthog.DISTINCT_ID_STRATEGY_CUSTOM,
        resolve_distinct_id=lambda s, j: "tenant_resolved_007",
        client=mock_client,
    )
    obs_custom.attach_to_session(mock_session, job_ctx=mock_job_ctx)
    assert obs_custom.distinct_id == "tenant_resolved_007"


def test_observer_pii_redaction() -> None:
    """Tests PII redaction of credit cards, SSNs, emails, phone numbers, and custom patterns."""
    mock_client = MagicMock()
    observer = posthog.PostHogAgentObserver(
        session_id="session_pii_test",
        redact_pii=True,
        redact_patterns=[(r"ACCOUNT_\d+", "[REDACTED_ACCOUNT]")],
        custom_redactor=lambda s: s.replace("super_secret", "******"),
        client=mock_client,
    )

    sample_prompt = (
        "User 4111 2222 3333 4444 with SSN 123-45-6789 and email alice@company.com "
        "called from (555) 123-4567 regarding ACCOUNT_9876 with code super_secret."
    )

    redacted = observer.redact_text(sample_prompt)
    assert "4111 2222 3333 4444" not in redacted
    assert "[REDACTED_CC]" in redacted
    assert "123-45-6789" not in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "alice@company.com" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "(555) 123-4567" not in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "ACCOUNT_9876" not in redacted
    assert "[REDACTED_ACCOUNT]" in redacted
    assert "super_secret" not in redacted
    assert "******" in redacted

    # Test record_llm_metrics captures redacted prompt and completion
    mock_llm = MagicMock(
        type="LLMMetrics",
        input_tokens=50,
        output_tokens=25,
        duration=0.5,
        time_to_first_token=0.1,
        model="gpt-4o",
        cancelled=False,
    )
    mock_llm.prompt = "My credit card is 4111-2222-3333-4444."
    mock_llm.completion = "Confirmation sent to user@test.com."

    observer.record_llm_metrics(mock_llm)
    assert mock_client.capture.called
    call_args = mock_client.capture.call_args[1]
    assert call_args["event"] == "$ai_generation"
    props = call_args["properties"]
    assert "[REDACTED_CC]" in props["$ai_input"]
    assert "4111-2222-3333-4444" not in props["$ai_input"]
    assert "[REDACTED_EMAIL]" in props["$ai_output_choices"][0]["content"]
    assert "user@test.com" not in props["$ai_output_choices"][0]["content"]


def test_observer_deterministic_sampling() -> None:
    """Tests deterministic sampling rate logic and event exclusion."""
    mock_client = MagicMock()

    # 1. 0% sampling rate excludes all events
    obs_zero = posthog.PostHogAgentObserver(
        session_id="session_zero_sample",
        sampling_rate=0.0,
        client=mock_client,
    )
    assert obs_zero.is_sampled() is False

    mock_llm = MagicMock(
        type="LLMMetrics",
        input_tokens=10,
        output_tokens=5,
        duration=0.2,
        time_to_first_token=0.1,
        model="gpt-4o",
        cancelled=False,
    )
    obs_zero.record_llm_metrics(mock_llm)
    assert not mock_client.capture.called

    # 2. 100% sampling rate includes all events
    obs_full = posthog.PostHogAgentObserver(
        session_id="session_full_sample",
        sampling_rate=1.0,
        client=mock_client,
    )
    assert obs_full.is_sampled() is True

    obs_full.record_llm_metrics(mock_llm)
    assert mock_client.capture.called
    assert mock_client.capture.call_args[1]["event"] == "$ai_generation"

    # 3. Determinism: identical key yields identical sampling decision
    obs_half1 = posthog.PostHogAgentObserver(
        session_id="deterministic_sess_abc", sampling_rate=0.5, client=mock_client
    )
    obs_half2 = posthog.PostHogAgentObserver(
        session_id="deterministic_sess_abc", sampling_rate=0.5, client=mock_client
    )
    assert obs_half1.is_sampled() == obs_half2.is_sampled()


def test_posthog_doctor_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests posthog.doctor() diagnostics and preflight verification."""
    # Ensure env variable and live network do not interfere with hermetic test
    monkeypatch.delenv("POSTHOG_API_KEY", raising=False)
    monkeypatch.setattr(
        "livekit.plugins.posthog._doctor._check_endpoint_reachability",
        lambda endpoint, timeout_seconds: (True, "Endpoint reachable (status=200)"),
    )

    # 1. Missing API key test
    missing_report = posthog.doctor(api_key="")
    assert missing_report.ok is False
    api_key_check = next(c for c in missing_report.checks if c.name == "api_key")
    assert api_key_check.ok is False
    assert "Missing" in api_key_check.message

    # 2. Successful doctor diagnostics with mock reachability
    report = posthog.doctor(
        api_key="phc_livekit_test_key_12345",
        host="https://us.i.posthog.com",
        personal_api_key="phx_test_personal_key",
        project_id="12345",
    )
    assert report.ok is True
    assert report.host == "https://us.i.posthog.com"
    assert report.plugin_version == posthog.__version__

    check_names = [c.name for c in report.checks]
    assert "api_key" in check_names
    assert "posthog_sdk" in check_names
    assert "host_reachability" in check_names
    assert "query_api_config" in check_names
    assert all(c.ok for c in report.checks)

    # 3. Test report serialization and doctor_json
    report_dict = report.to_dict()
    assert report_dict["ok"] is True
    assert len(report_dict["checks"]) == 4

    report_json_str = posthog.doctor_json(api_key="phc_livekit_test_key_12345")
    assert '"ok": true' in report_json_str.lower()


def test_feature_flags_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests PostHog feature flags evaluation using evaluate_flags and offline fallback."""
    monkeypatch.delenv("POSTHOG_API_KEY", raising=False)

    mock_evaluated = MagicMock(spec=FeatureFlagEvaluations)
    mock_evaluated.is_enabled.return_value = True
    mock_evaluated.get_flag.return_value = "variant-b"
    mock_evaluated.get_flag_payload.return_value = {"prompt": "Be concise."}

    mock_client = MagicMock(spec=posthog_sdk.Posthog)
    mock_client.evaluate_flags.return_value = mock_evaluated
    flags = posthog.PostHogFeatureFlags(client=mock_client, default_distinct_id="user_123")

    assert flags.is_feature_enabled("v2_funnel_card", default=True) is True
    mock_evaluated.is_enabled.assert_called_with("v2_funnel_card", default_value=True)
    assert flags.get_feature_flag("voice_model") == "variant-b"
    assert flags.get_prompt_variant("system_prompt", fallback_prompt="default") == "Be concise."
    mock_evaluated.get_flag_payload.assert_called_with("system_prompt")
    assert mock_client.evaluate_flags.called

    # Test offline fallback when no API key and client is None
    offline_flags = posthog.PostHogFeatureFlags(client=None)
    assert offline_flags.client is None
    assert offline_flags.is_feature_enabled("v2_funnel_card", default=False) is False
    assert offline_flags.get_prompt_variant("system_prompt", fallback_prompt="default") == "default"


def _make_mock_http_session(
    *,
    status: int = 200,
    json_data: dict[str, object] | None = None,
    text_data: str = "",
) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.json = AsyncMock(return_value=json_data or {})
    mock_resp.text = AsyncMock(return_value=text_data)
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.closed = False
    mock_session.post.return_value = mock_resp
    mock_session.close = AsyncMock()
    return mock_session


@pytest.mark.asyncio
async def test_posthog_query_tools_real_api_contract() -> None:
    """Tests PostHogQueryTools against mocked PostHog /api/projects/{id}/query/ responses."""
    mock_session = _make_mock_http_session(
        status=200,
        json_data={
            "columns": ["event", "total"],
            "results": [["$pageview", 48200], ["user_signed_up", 1240]],
            "hasMore": False,
        },
    )

    async with posthog.PostHogQueryTools(
        personal_api_key="phx_test_personal_key",
        project_id="98765",
        host="https://us.i.posthog.com",
        http_session=mock_session,
    ) as tools:
        registered = tools.get_tools()
        assert len(registered) == 3
        tool_names = {t.info.name for t in registered}
        assert tool_names == {"query_hogql", "query_event_counts", "query_errors"}
        assert tools.query_hogql is not None
        assert tools.query_event_counts is not None
        assert tools.query_errors is not None

        # 1. HogQL query normalizes ingestion host and hits the official PostHog Query API endpoint
        summary = await tools._query_hogql_impl("SELECT event, count() AS total FROM events")
        assert "$pageview" in summary
        assert "48200" in summary

        post_call = mock_session.post.call_args
        assert post_call[0][0] == "https://us.posthog.com/api/projects/98765/query/"
        assert post_call[1]["headers"]["Authorization"] == "Bearer phx_test_personal_key"
        assert post_call[1]["json"]["query"]["kind"] == "HogQLQuery"

        # 2. Event counts helper builds safe allowlisted interval HogQL
        counts_summary = await tools._query_event_counts_impl(timeframe="24h", limit=5)
        assert "Top events (24h)" in counts_summary
        sent_query = mock_session.post.call_args[1]["json"]["query"]["query"]
        assert "INTERVAL 24 HOUR" in sent_query
        assert "LIMIT 5" in sent_query

        # 3. Errors helper queries $exception events
        errors_summary = await tools._query_errors_impl(timeframe="7d", limit=3)
        assert "Top exceptions (7d)" in errors_summary
        err_query = mock_session.post.call_args[1]["json"]["query"]["query"]
        assert "event = '$exception'" in err_query
        assert "INTERVAL 7 DAY" in err_query


@pytest.mark.asyncio
async def test_posthog_query_tools_validation_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests timeframe validation, missing credentials, and HTTP error handling."""
    monkeypatch.delenv("POSTHOG_PERSONAL_API_KEY", raising=False)
    monkeypatch.delenv("POSTHOG_PROJECT_ID", raising=False)

    # 1. Unconfigured credentials return honest error without fake data
    unconfigured = posthog.PostHogQueryTools()
    err_msg = await unconfigured._query_hogql_impl("SELECT count() FROM events")
    assert "POSTHOG_PERSONAL_API_KEY" in err_msg

    # 2. Invalid timeframe is rejected before issuing any request
    mock_session = _make_mock_http_session(status=200, json_data={"columns": [], "results": []})
    tools = posthog.PostHogQueryTools(
        personal_api_key="phx_test_key",
        project_id="12345",
        http_session=mock_session,
    )
    bad_tf = await tools._query_event_counts_impl(timeframe="1h; DROP TABLE events")
    assert "Unsupported timeframe" in bad_tf
    assert not mock_session.post.called

    # 3. HTTP error from PostHog API is surfaced cleanly
    error_session = _make_mock_http_session(status=401, text_data="Invalid personal API key")
    err_tools = posthog.PostHogQueryTools(
        personal_api_key="phx_bad_key",
        project_id="12345",
        http_session=error_session,
    )
    api_err = await err_tools._query_errors_impl(timeframe="24h")
    assert "status=401" in api_err
    await err_tools.aclose()

    # 4. Large HogQL results are safely truncated for voice LLM context
    huge_result = posthog.PostHogQueryResult(
        columns=["trace"],
        results=[["x" * 5000]],
    )
    truncated = posthog.PostHogQueryTools._format_result_summary(huge_result)
    assert len(truncated) == 2000
    assert truncated.endswith("...")


def test_caller_identification_privacy_and_hashing() -> None:
    """Tests privacy-safe caller identification: blocked PII keys, phone SHA-256 hashing, and allowlists."""
    mock_client = MagicMock(spec=posthog_sdk.Posthog)
    observer = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_call_123",
        auto_identify=False,
        hash_sensitive_keys=True,
        client=mock_client,
    )

    raw_props = {
        "email": "caller@example.com",
        "full_name": "Jane Doe",
        "address": "123 Elm St",
        "ssn": "123-45-6789",
        "sip.phoneNumber": "+14155552671",
        "subscription_tier": "enterprise",
        "language": "es",
    }

    # 1. Direct identify call with default blocking and hashing (uses PostHog v8 .set())
    observer.identify(distinct_id="user_caller_1", properties=raw_props)

    assert mock_client.set.called
    id_call = mock_client.set.call_args[1]
    assert id_call["distinct_id"] == "user_caller_1"
    identified_props = id_call["properties"]

    # Blocked PII must not appear
    assert "email" not in identified_props
    assert "full_name" not in identified_props
    assert "address" not in identified_props
    assert "ssn" not in identified_props

    # Non-PII fields must be preserved
    assert identified_props["subscription_tier"] == "enterprise"
    assert identified_props["language"] == "es"

    # Phone numbers must be SHA-256 hashed, not raw
    assert identified_props["sip.phoneNumber"].startswith("hash_")
    assert "+14155552671" not in identified_props["sip.phoneNumber"]

    # 2. When hash_sensitive_keys is False and no allowlist, phone is dropped as PII
    mock_client.reset_mock()
    no_hash_obs = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_call_123",
        hash_sensitive_keys=False,
        client=mock_client,
    )
    no_hash_obs.identify(properties=raw_props)
    no_hash_props = mock_client.set.call_args[1]["properties"]
    assert "sip.phoneNumber" not in no_hash_props
    assert no_hash_props["subscription_tier"] == "enterprise"

    # 3. Strict allowlist test
    mock_client.reset_mock()
    allowlist_obs = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_call_123",
        identify_allowlist=["subscription_tier", "language"],
        client=mock_client,
    )
    allowlist_obs.identify(properties=raw_props)

    allowlist_props = mock_client.set.call_args[1]["properties"]
    assert set(allowlist_props.keys()) == {"subscription_tier", "language"}


def test_auto_identify_opt_in_lifecycle() -> None:
    """Tests that auto_identify=False (default) does not identify, and auto_identify=True identifies safely."""
    # 1. Default: auto_identify=False
    mock_client = MagicMock(spec=posthog_sdk.Posthog)
    obs_default = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_call_default",
        client=mock_client,
    )

    mock_participant = MagicMock()
    mock_participant.attributes = {
        "subscription_tier": "pro",
        "sip.phoneNumber": "+12025550199",
        "email": "leak@example.com",
    }
    mock_session = MagicMock()
    mock_session.remote_participant = mock_participant

    obs_default.attach_to_session(mock_session)
    assert not mock_client.set.called

    # 2. Opt-in: auto_identify=True
    mock_client.reset_mock()
    obs_opt_in = posthog.PostHogAgentObserver(
        api_key="phc_test_key",
        session_id="session_call_opt_in",
        auto_identify=True,
        client=mock_client,
    )

    obs_opt_in.attach_to_session(mock_session)
    assert mock_client.set.called
    call_kwargs = mock_client.set.call_args[1]
    props = call_kwargs["properties"]

    assert "email" not in props
    assert props["subscription_tier"] == "pro"
    assert props["sip.phoneNumber"].startswith("hash_")
    assert obs_opt_in._identified is True

    # Re-attaching does not emit identify twice
    mock_client.reset_mock()
    obs_opt_in.attach_to_session(mock_session)
    assert not mock_client.set.called


def test_observe_helper_with_real_agent_session() -> None:
    """Tests posthog.observe() end-to-end event wiring with a real AgentSession instance."""
    mock_client = MagicMock(spec=posthog_sdk.Posthog)
    session: AgentSession[None] = AgentSession()

    observer = posthog.observe(
        session,
        session_id="real_agent_session_1",
        client=mock_client,
    )
    assert observer.client is mock_client

    llm_metrics = LLMMetrics(
        label="livekit.plugins.openai.LLM",
        request_id="req_real_1",
        timestamp=1700000000.0,
        duration=0.35,
        ttft=0.12,
        cancelled=False,
        completion_tokens=20,
        prompt_tokens=80,
        prompt_cached_tokens=0,
        total_tokens=100,
        tokens_per_second=57.1,
        metadata=Metadata(model_name="gpt-4o-mini", model_provider="openai"),
    )
    session.emit("metrics_collected", MetricsCollectedEvent(metrics=llm_metrics))
    assert mock_client.capture.called
    assert mock_client.capture.call_args[1]["event"] == "$ai_generation"

    session.emit("close", CloseEvent(reason=CloseReason.USER_INITIATED))
    assert mock_client.flush.called


@pytest.mark.asyncio
async def test_observer_owned_client_lifecycle_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests owned PostHog client creation, shutdown(), sampling skip, and legacy identify()."""
    created_client = MagicMock(spec=posthog_sdk.Posthog)
    posthog_ctor = MagicMock(return_value=created_client)
    monkeypatch.setattr(posthog_sdk, "Posthog", posthog_ctor)

    observer = posthog.PostHogAgentObserver(
        api_key="phc_owned_key",
        host="https://analytics.example.com",
        session_id="owned_session_1",
        project_id="42",
        auto_identify=True,
    )
    assert observer._owns_client is True
    posthog_ctor.assert_called_once_with(
        project_api_key="phc_owned_key",
        host="https://analytics.example.com",
        flush_at=10,
    )

    # Custom self-hosted host is preserved in session replay URLs
    assert (
        observer.link_session_replay("room-1", "caller-1")
        == "https://analytics.example.com/project/42/replay/owned_session_1"
    )

    # Extract participant JSON metadata via job_ctx.room.remote_participants
    mock_job_ctx = MagicMock()
    mock_job_ctx.room.remote_participants = {
        "p1": SimpleNamespace(
            attributes=None,
            metadata=json.dumps({"subscription_tier": "scale", "email": "drop@example.com"}),
        )
    }
    observer.attach_to_session(MagicMock(), job_ctx=mock_job_ctx)
    assert created_client.set.called
    assert created_client.set.call_args[1]["properties"] == {"subscription_tier": "scale"}

    # on_session_close flushes; on_shutdown calls shutdown() on owned client
    observer.on_session_close()
    assert created_client.flush.called
    assert not created_client.shutdown.called

    await observer.on_shutdown(reason="job_exit")
    assert created_client.shutdown.called

    # Sampling 0.0 skips identify()
    created_client.reset_mock()
    unsampled = posthog.PostHogAgentObserver(
        session_id="unsampled_1",
        sampling_rate=0.0,
        client=created_client,
    )
    unsampled.identify(properties={"plan": "pro"})
    assert not created_client.set.called

    # Legacy posthog<6 client without .set() falls back to .identify()
    legacy_client = SimpleNamespace(identify=MagicMock())
    legacy_obs = posthog.PostHogAgentObserver(session_id="legacy_1", client=legacy_client)
    legacy_obs.identify(distinct_id="user_legacy", properties={"plan": "starter"})
    legacy_client.identify.assert_called_once_with(
        distinct_id="user_legacy",
        properties={"plan": "starter"},
    )


def test_observer_session_report_fallbacks() -> None:
    """Tests SessionReport duration fallback (timestamp - started_at) and legacy .messages."""
    mock_client = MagicMock(spec=posthog_sdk.Posthog)
    observer = posthog.PostHogAgentObserver(session_id="report_fallback_1", client=mock_client)

    legacy_report = SimpleNamespace(
        model_usage=None,
        input_tokens=40,
        output_tokens=15,
        duration=None,
        started_at=1000.0,
        timestamp=1012.5,
        chat_history=SimpleNamespace(messages=["m1", "m2"]),
        job_id="job_legacy",
        room="room_legacy",
    )
    observer.record_session_usage(legacy_report)
    props = mock_client.capture.call_args[1]["properties"]
    assert props["duration"] == 12.5
    assert props["total_tokens"] == 55
    assert props["turns_count"] == 2


@pytest.mark.asyncio
async def test_tools_webrtc_data_channel_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests WebRTC data packet publishing and edge-case validations in PostHogQueryTools."""
    monkeypatch.delenv("POSTHOG_PROJECT_ID", raising=False)

    mock_room = MagicMock()
    mock_room.local_participant.publish_data = AsyncMock()
    mock_session = _make_mock_http_session(
        status=200,
        json_data={"columns": ["event", "total"], "results": [["$pageview", 12]]},
    )

    async with posthog.PostHogQueryTools(
        personal_api_key="phx_key",
        project_id="123",
        livekit_room=mock_room,
        http_session=mock_session,
    ) as tools:
        # 1. Empty query returns clean validation error
        assert await tools._query_hogql_impl("   ") == "Query cannot be empty."

        # 2. Invalid timeframe on query_errors is rejected
        bad_err_tf = await tools._query_errors_impl(timeframe="99y")
        assert "Unsupported timeframe" in bad_err_tf

        # 3. Valid query publishes structured packet over LiveKit data channel
        await tools._query_hogql_impl("SELECT event, count() AS total FROM events")
        await asyncio.sleep(0)

        assert mock_room.local_participant.publish_data.called
        pub_args, pub_kwargs = mock_room.local_participant.publish_data.call_args
        packet = json.loads(pub_args[0].decode())
        assert packet["type"] == "posthog_query_result"
        assert packet["tool"] == "query_hogql"
        assert packet["rows"] == [["$pageview", 12]]
        assert pub_kwargs["reliable"] is True
        assert pub_kwargs["topic"] == "posthog-query-result"

    # 4. Missing project_id raises ValueError on execute_hogql
    missing_proj = posthog.PostHogQueryTools(personal_api_key="phx_key", http_session=mock_session)
    with pytest.raises(ValueError, match="POSTHOG_PROJECT_ID"):
        await missing_proj.execute_hogql("SELECT 1")

    # 5. Empty results and column-less row formatting
    empty_res = posthog.PostHogQueryResult(columns=["a"], results=[])
    assert "no matching records found" in posthog.PostHogQueryTools._format_result_summary(
        empty_res
    )
    no_cols_res = posthog.PostHogQueryResult(columns=[], results=[["alpha", 99]])
    assert "alpha, 99" in posthog.PostHogQueryTools._format_result_summary(no_cols_res)


def test_feature_flags_legacy_sdk_and_error_fallbacks() -> None:
    """Tests legacy PostHog SDK fallback methods, string prompt payloads, and error resilience."""
    legacy_client = SimpleNamespace(
        get_feature_flag=MagicMock(return_value="variant-legacy"),
        get_feature_flag_payload=MagicMock(return_value="Speak calmly and clearly."),
    )
    flags = posthog.PostHogFeatureFlags(client=legacy_client, default_distinct_id="user_legacy")

    assert flags.is_feature_enabled("beta_tool") is True
    assert flags.get_feature_flag("voice_model") == "variant-legacy"
    assert (
        flags.get_prompt_variant("prompt_exp", fallback_prompt="default")
        == "Speak calmly and clearly."
    )

    # Exception resilience returns defaults cleanly
    broken_client = SimpleNamespace(
        get_feature_flag=MagicMock(side_effect=RuntimeError("network down")),
        get_feature_flag_payload=MagicMock(side_effect=RuntimeError("network down")),
    )
    broken_flags = posthog.PostHogFeatureFlags(client=broken_client)
    assert broken_flags.is_feature_enabled("flag_a", default=True) is True
    assert broken_flags.get_feature_flag("flag_b", default="fallback") == "fallback"
    assert broken_flags.get_prompt_variant("flag_c", fallback_prompt="safe") == "safe"


@pytest.mark.asyncio
async def test_doctor_in_event_loop_and_reachability_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests doctor() inside an active event loop and _check_endpoint_reachability branches."""
    # Inside an active event loop, network probe is skipped safely
    report = posthog.doctor(api_key="phc_livekit_event_loop_key")
    host_check = next(c for c in report.checks if c.name == "host_reachability")
    assert host_check.ok is True
    assert "Skipped" in host_check.message

    # 1. 200 OK response
    ok_resp = MagicMock(status=200)
    ok_resp.__enter__.return_value = ok_resp
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: ok_resp)
    ok, msg = _check_endpoint_reachability(endpoint="https://us.i.posthog.com", timeout_seconds=1.0)
    assert ok is True
    assert "status=200" in msg

    # 2. 401 HTTPError still counts as reachable (< 500)
    def _raise_401(req: object, timeout: float) -> object:
        raise urllib.error.HTTPError(
            url="https://us.i.posthog.com",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=None,  # type: ignore[arg-type]
        )

    monkeypatch.setattr("urllib.request.urlopen", _raise_401)
    ok_401, msg_401 = _check_endpoint_reachability(
        endpoint="https://us.i.posthog.com", timeout_seconds=1.0
    )
    assert ok_401 is True
    assert "status=401" in msg_401

    # 3. 503 HTTPError counts as not ok
    def _raise_503(req: object, timeout: float) -> object:
        raise urllib.error.HTTPError(
            url="https://us.i.posthog.com",
            code=503,
            msg="Unavailable",
            hdrs=None,
            fp=None,  # type: ignore[arg-type]
        )

    monkeypatch.setattr("urllib.request.urlopen", _raise_503)
    ok_503, _ = _check_endpoint_reachability(
        endpoint="https://us.i.posthog.com", timeout_seconds=1.0
    )
    assert ok_503 is False

    # 4. URLError returns unreachable
    def _raise_url_err(req: object, timeout: float) -> object:
        raise urllib.error.URLError("DNS lookup failed")

    monkeypatch.setattr("urllib.request.urlopen", _raise_url_err)
    ok_url, msg_url = _check_endpoint_reachability(
        endpoint="https://us.i.posthog.com", timeout_seconds=1.0
    )
    assert ok_url is False
    assert "unreachable" in msg_url.lower()
