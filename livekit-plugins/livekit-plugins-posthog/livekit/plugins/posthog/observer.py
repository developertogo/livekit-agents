# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import posthog
from livekit.agents.metrics import (
    EOUMetrics,
    InterruptionMetrics,
    LLMMetrics,
    RealtimeModelMetrics,
    STTMetrics,
    TTSMetrics,
)

from .feature_flags import PostHogFeatureFlags
from .log import logger

if TYPE_CHECKING:
    from livekit.agents.job import JobContext
    from livekit.agents.voice.agent_session import AgentSession
    from livekit.agents.voice.events import CloseEvent, MetricsCollectedEvent

DISTINCT_ID_STRATEGY_SESSION_ID = "session_id"
DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY = "participant_identity"
DISTINCT_ID_STRATEGY_ROOM_NAME = "room_name"
DISTINCT_ID_STRATEGY_PARTICIPANT_METADATA = "participant_metadata"
DISTINCT_ID_STRATEGY_CUSTOM = "custom"

DEFAULT_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Credit cards (13 to 16 digits, with optional spaces or hyphens)
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CC]"),
    # US Social Security Number (SSN: 3-2-4 digits)
    (re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b"), "[REDACTED_SSN]"),
    # Email address
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # Phone numbers (various formats)
    (
        re.compile(r"\b(?:\+?1[-. ]?)?\(?([0-9]{3})\)?[-. ]?([0-9]{3})[-. ]?([0-9]{4})\b"),
        "[REDACTED_PHONE]",
    ),
)

BLOCKED_PII_KEYS: frozenset[str] = frozenset(
    {
        "phone",
        "phonenumber",
        "phone_number",
        "sip.phonenumber",
        "sip.callerid",
        "email",
        "email_address",
        "name",
        "full_name",
        "first_name",
        "last_name",
        "ssn",
        "social_security_number",
        "credit_card",
        "address",
        "street",
        "zip",
        "zipcode",
    }
)


def _normalize_app_host(host: str) -> str:
    """Converts PostHog ingestion hostnames (us.i/eu.i) to app hostnames for web links."""
    clean = host.rstrip("/")
    for ingest, app in (
        ("://us.i.posthog.com", "://us.posthog.com"),
        ("://eu.i.posthog.com", "://eu.posthog.com"),
    ):
        if clean.endswith(ingest):
            return clean[: -len(ingest)] + app
    return clean


def _extract_model_and_provider(m: Any) -> tuple[str, str]:
    """Extracts model name and provider from LiveKit metrics metadata with safe fallbacks."""
    metadata = getattr(m, "metadata", None)
    model_name = getattr(metadata, "model_name", None) if metadata is not None else None
    model_provider = getattr(metadata, "model_provider", None) if metadata is not None else None

    if not isinstance(model_name, str) or not model_name:
        raw_model = getattr(m, "model", None) or getattr(m, "label", None)
        model_name = raw_model if isinstance(raw_model, str) and raw_model else "unknown"

    if not isinstance(model_provider, str) or not model_provider:
        raw_provider = getattr(m, "provider", None)
        model_provider = (
            raw_provider if isinstance(raw_provider, str) and raw_provider else "unknown"
        )

    return model_name, model_provider


class PostHogAgentObserver:
    """Subscribes to LiveKit Agent metrics and emits standardized PostHog events
    for AI observability ($ai_generation), conversational interruptions,
    voice latency waterfalls (TTS, STT, EOU), Session Replay cross-linking, and session reports.
    """

    def __init__(
        self,
        api_key: str | None = None,
        host: str | None = None,
        session_id: str | None = None,
        project_id: str | None = None,
        distinct_id: str | None = None,
        distinct_id_strategy: str = DISTINCT_ID_STRATEGY_SESSION_ID,
        distinct_id_metadata_key: str = "user_id",
        resolve_distinct_id: Callable[[Any, Any], str | None] | None = None,
        redact_pii: bool = False,
        redact_patterns: Sequence[tuple[re.Pattern[str] | str, str]] | None = None,
        custom_redactor: Callable[[str], str] | None = None,
        sampling_rate: float = 1.0,
        sampling_key: str = "distinct_id",
        auto_identify: bool = False,
        identify_allowlist: Sequence[str] | None = None,
        hash_sensitive_keys: bool = True,
        flush_at: int = 10,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("POSTHOG_API_KEY")
        self.host = host or os.getenv("POSTHOG_HOST", "https://us.i.posthog.com")
        self.session_id = session_id or f"session_{int(time.time())}"
        self.project_id = project_id or os.getenv("POSTHOG_PROJECT_ID")
        self.flush_at = max(1, int(flush_at))

        self.explicit_distinct_id = distinct_id
        self.distinct_id_strategy = distinct_id_strategy
        self.distinct_id_metadata_key = distinct_id_metadata_key
        self.resolve_distinct_id = resolve_distinct_id
        self._resolved_distinct_id = distinct_id or self.session_id

        # Privacy-Safe Caller Identification
        self.auto_identify = auto_identify
        self.identify_allowlist: set[str] | None = (
            set(identify_allowlist) if identify_allowlist else None
        )
        self.hash_sensitive_keys = hash_sensitive_keys
        self._identified: bool = False

        # Sampling configuration
        self.sampling_rate = max(0.0, min(1.0, float(sampling_rate)))
        self.sampling_key = sampling_key

        # PII Redaction
        self.redact_pii = redact_pii
        self.custom_redactor = custom_redactor
        self._compiled_patterns: list[tuple[re.Pattern[str], str]] = []
        if self.redact_pii:
            self._compiled_patterns.extend(DEFAULT_PII_PATTERNS)
        if redact_patterns:
            for pat, repl in redact_patterns:
                c_pat = re.compile(pat) if isinstance(pat, str) else pat
                self._compiled_patterns.append((c_pat, repl))

        # Initialize PostHog client only when an API key is configured and no client is injected
        self.client: Any | None = client
        self._owns_client = False
        if self.client is None:
            if self.api_key:
                try:
                    posthog_cls: Any = getattr(posthog, "Posthog", None)
                    if posthog_cls is not None:
                        self.client = posthog_cls(
                            project_api_key=self.api_key,
                            host=self.host,
                            flush_at=self.flush_at,
                        )
                        self._owns_client = True
                except Exception as e:
                    logger.warning("Failed to initialize PostHog client", exc_info=e)
                    self.client = None
            else:
                logger.warning("POSTHOG_API_KEY is not set; PostHog telemetry capture is disabled")

        # Share client with PostHogFeatureFlags without re-initializing when client is disabled
        self.flags = PostHogFeatureFlags(
            api_key="" if self.client is None else self.api_key,
            host=self.host,
            client=self.client,
            default_distinct_id=self._resolved_distinct_id,
        )

        # Lifecycle tracking
        self._session: AgentSession[Any] | Any | None = None
        self._job_ctx: JobContext | Any | None = None
        self._session_completed_emitted: bool = False

    @property
    def distinct_id(self) -> str:
        """Returns the resolved distinct_id used for PostHog event ingestion and flag evaluation."""
        return self._resolved_distinct_id

    def redact_text(self, text: str) -> str:
        """Applies custom redactor and compiled regex patterns to sanitize sensitive text."""
        if not self.redact_pii and not self.custom_redactor and not self._compiled_patterns:
            return text

        res = text
        if self.custom_redactor:
            try:
                res = self.custom_redactor(res)
            except Exception as e:
                logger.warning("Error in custom_redactor", exc_info=e)

        for pattern, replacement in self._compiled_patterns:
            res = pattern.sub(replacement, res)
        return res

    def redact_properties(self, props: dict[str, Any]) -> dict[str, Any]:
        """Recursively sanitizes string fields within an event's properties dictionary."""
        if not self.redact_pii and not self.custom_redactor and not self._compiled_patterns:
            return props

        sanitized: dict[str, Any] = {}
        for k, v in props.items():
            if isinstance(v, str):
                sanitized[k] = self.redact_text(v)
            elif isinstance(v, list):
                sanitized[k] = [
                    self.redact_text(item)
                    if isinstance(item, str)
                    else (self.redact_properties(item) if isinstance(item, dict) else item)
                    for item in v
                ]
            elif isinstance(v, dict):
                sanitized[k] = self.redact_properties(v)
            else:
                sanitized[k] = v
        return sanitized

    def is_sampled(self) -> bool:
        """Determines deterministically whether this session should emit events based on sampling_rate."""
        if self.sampling_rate >= 1.0:
            return True
        if self.sampling_rate <= 0.0:
            return False

        sample_key_value = (
            self.distinct_id if self.sampling_key == "distinct_id" else self.session_id
        )
        hash_input = f"posthog_v1:{self.sampling_key}:{sample_key_value}".encode()
        hash_val = int(hashlib.sha256(hash_input).hexdigest(), 16)
        threshold = int(self.sampling_rate * ((1 << 256) - 1))
        return hash_val <= threshold

    def _capture(self, event: str, properties: dict[str, Any]) -> None:
        """Emits an event to PostHog if the session is included in sampling and client is available."""
        if not self.is_sampled():
            logger.debug(
                "Event '%s' skipped due to sampling (rate=%.2f, key=%s)",
                event,
                self.sampling_rate,
                self.sampling_key,
            )
            return

        if self.client:
            try:
                self.client.capture(
                    distinct_id=self.distinct_id,
                    event=event,
                    properties=properties,
                )
            except Exception as e:
                logger.error("Failed to capture %s event", event, exc_info=e)

    def _update_distinct_id(
        self,
        session: AgentSession[Any] | Any,
        job_ctx: JobContext | Any | None = None,
    ) -> None:
        """Resolves distinct_id based on strategy, participant, or custom resolver."""
        if self.explicit_distinct_id:
            self._resolved_distinct_id = self.explicit_distinct_id
            self.flags.default_distinct_id = self._resolved_distinct_id
            return

        resolved: str | None = None

        if self.distinct_id_strategy == DISTINCT_ID_STRATEGY_SESSION_ID:
            resolved = self.session_id

        elif self.distinct_id_strategy == DISTINCT_ID_STRATEGY_ROOM_NAME:
            if job_ctx and hasattr(job_ctx, "room") and getattr(job_ctx.room, "name", None):
                resolved = job_ctx.room.name
            elif session and hasattr(session, "room") and getattr(session.room, "name", None):
                resolved = session.room.name

        elif self.distinct_id_strategy == DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY:
            if (
                job_ctx
                and hasattr(job_ctx, "room")
                and hasattr(job_ctx.room, "remote_participants")
            ):
                remotes = getattr(job_ctx.room, "remote_participants", {})
                if remotes:
                    resolved = next(iter(remotes.values())).identity
            if not resolved and session and hasattr(session, "remote_participant"):
                resolved = getattr(session.remote_participant, "identity", None)

        elif self.distinct_id_strategy == DISTINCT_ID_STRATEGY_PARTICIPANT_METADATA:
            metadata_raw: Any = None
            if (
                job_ctx
                and hasattr(job_ctx, "room")
                and hasattr(job_ctx.room, "remote_participants")
            ):
                remotes = getattr(job_ctx.room, "remote_participants", {})
                if remotes:
                    p = next(iter(remotes.values()))
                    metadata_raw = getattr(p, "metadata", None) or getattr(p, "attributes", None)
            if not metadata_raw and session and hasattr(session, "remote_participant"):
                p = session.remote_participant
                metadata_raw = getattr(p, "metadata", None) or getattr(p, "attributes", None)

            if metadata_raw:
                if isinstance(metadata_raw, dict):
                    resolved = str(metadata_raw.get(self.distinct_id_metadata_key, "")) or None
                elif isinstance(metadata_raw, str):
                    try:
                        parsed = json.loads(metadata_raw)
                        if isinstance(parsed, dict):
                            resolved = str(parsed.get(self.distinct_id_metadata_key, "")) or None
                    except Exception:
                        pass

        elif self.distinct_id_strategy == DISTINCT_ID_STRATEGY_CUSTOM and self.resolve_distinct_id:
            try:
                resolved = self.resolve_distinct_id(session, job_ctx)
            except Exception as e:
                logger.warning("Error in custom resolve_distinct_id", exc_info=e)

        self._resolved_distinct_id = resolved or self.session_id
        self.flags.default_distinct_id = self._resolved_distinct_id
        logger.debug(
            "Resolved distinct_id=%s (strategy=%s)",
            self._resolved_distinct_id,
            self.distinct_id_strategy,
        )

    def _sanitize_identify_properties(self, props: dict[str, Any]) -> dict[str, Any]:
        """Sanitizes caller attributes before emitting to PostHog:
        - If identify_allowlist is set, drops keys outside the allowlist.
        - If hash_sensitive_keys is True, hashes phone numbers/callers via SHA-256.
        - If allowlist is not set, automatically blocks known PII keys (phone, email, name, ssn, address).
        - Redacts sensitive text using redact_properties().
        """
        sanitized: dict[str, Any] = {}

        for key, val in props.items():
            normalized_key = key.lower().replace("-", "_").replace(" ", "_")

            # 1. Allowlist enforcement
            if self.identify_allowlist is not None:
                if (
                    key not in self.identify_allowlist
                    and normalized_key not in self.identify_allowlist
                ):
                    continue

            # 2. Hash sensitive phone/caller identifiers if enabled
            if self.hash_sensitive_keys and (
                "phone" in normalized_key or "caller" in normalized_key
            ):
                if isinstance(val, str) and val.strip():
                    hashed = hashlib.sha256(val.strip().encode()).hexdigest()[:16]
                    sanitized[key] = f"hash_{hashed}"
                continue

            # 3. Block known PII keys when not explicitly permitted
            if self.identify_allowlist is None and normalized_key in BLOCKED_PII_KEYS:
                logger.debug("Blocked PII property '%s' from person identification", key)
                continue

            sanitized[key] = val

        # 4. Redact remaining property text
        return self.redact_properties(sanitized)

    def identify(
        self,
        distinct_id: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """Safely identifies a caller in PostHog, enforcing privacy controls, allowlisting,
        hashing of phone numbers, and PII redaction.
        """
        target_id = distinct_id or self.distinct_id
        safe_props = self._sanitize_identify_properties(properties or {})

        if not self.is_sampled():
            logger.debug("identify() skipped due to sampling")
            return

        if self.client:
            try:
                set_fn = getattr(self.client, "set", None)
                if callable(set_fn):
                    set_fn(distinct_id=target_id, properties=safe_props)
                else:
                    self.client.identify(distinct_id=target_id, properties=safe_props)
                logger.debug(
                    "Identified person '%s' with %d sanitized properties",
                    target_id,
                    len(safe_props),
                )
            except Exception as e:
                logger.error("Failed to execute identify() for '%s'", target_id, exc_info=e)

    def _extract_participant_attributes(
        self,
        session: AgentSession[Any] | Any,
        job_ctx: JobContext | Any | None = None,
    ) -> dict[str, Any]:
        """Extracts attributes or metadata dictionary from connected participant."""
        attrs: dict[str, Any] = {}

        if job_ctx and hasattr(job_ctx, "room") and hasattr(job_ctx.room, "remote_participants"):
            remotes = getattr(job_ctx.room, "remote_participants", {})
            if remotes:
                p = next(iter(remotes.values()))
                raw_attrs = getattr(p, "attributes", None) or getattr(p, "metadata", None)
                if isinstance(raw_attrs, dict):
                    attrs.update(raw_attrs)
                elif isinstance(raw_attrs, str):
                    try:
                        parsed = json.loads(raw_attrs)
                        if isinstance(parsed, dict):
                            attrs.update(parsed)
                    except Exception:
                        pass

        if not attrs and session and hasattr(session, "remote_participant"):
            p = session.remote_participant
            raw_attrs = getattr(p, "attributes", None) or getattr(p, "metadata", None)
            if isinstance(raw_attrs, dict):
                attrs.update(raw_attrs)
            elif isinstance(raw_attrs, str):
                try:
                    parsed = json.loads(raw_attrs)
                    if isinstance(parsed, dict):
                        attrs.update(parsed)
                except Exception:
                    pass

        return attrs

    def attach_to_session(
        self,
        session: AgentSession[Any] | Any,
        job_ctx: JobContext | Any | None = None,
    ) -> None:
        """Attaches metrics listener and lifecycle hooks to a LiveKit AgentSession."""
        self._session = session
        self._job_ctx = job_ctx
        self._update_distinct_id(session, job_ctx)

        # Opt-in privacy-safe caller identification
        if self.auto_identify and not self._identified:
            participant_attrs = self._extract_participant_attributes(session, job_ctx)
            if participant_attrs:
                self.identify(properties=participant_attrs)
                self._identified = True

        if hasattr(session, "on"):
            session.on("metrics_collected", self.on_metrics_collected)
            session.on("close", self.on_session_close)
            logger.debug("Attached PostHogAgentObserver to session ('metrics_collected', 'close')")

        if job_ctx is not None and hasattr(job_ctx, "add_shutdown_callback"):
            job_ctx.add_shutdown_callback(self.on_shutdown)
            logger.debug("Registered PostHogAgentObserver shutdown callback with JobContext")

    def link_session_replay(
        self,
        livekit_room: str,
        participant_identity: str,
        replay_id: str | None = None,
    ) -> str:
        """Cross-links the LiveKit WebRTC voice session with PostHog Session Replay.
        Emits a $session_replay_link event so the voice session is indexed alongside replays.
        """
        rep_id = replay_id or self.session_id
        host_str = _normalize_app_host(self.host or "https://us.posthog.com")
        proj_id = self.project_id or "default"
        replay_url = f"{host_str}/project/{proj_id}/replay/{rep_id}"

        properties = {
            "$session_id": self.session_id,
            "livekit_room": livekit_room,
            "participant_identity": participant_identity,
            "replay_url": replay_url,
            "webrtc_stream_linked": True,
            "timestamp": time.time(),
        }

        self._capture("$session_replay_link", properties)
        return replay_url

    def on_metrics_collected(self, event: MetricsCollectedEvent | Any) -> None:
        """Dispatches collected LiveKit metrics into PostHog telemetry.

        Handles both ``MetricsCollectedEvent`` (standard in LiveKit Agents 1.x)
        and raw ``AgentMetrics`` instances.
        """
        m = (
            event.metrics
            if getattr(event, "type", None) == "metrics_collected" and hasattr(event, "metrics")
            else event
        )

        if isinstance(m, LLMMetrics):
            self.record_llm_metrics(m)
            return
        if isinstance(m, RealtimeModelMetrics):
            self.record_realtime_metrics(m)
            return
        if isinstance(m, InterruptionMetrics):
            self.record_interruption_metrics(m)
            return
        if isinstance(m, TTSMetrics):
            self.record_tts_metrics(m)
            return
        if isinstance(m, STTMetrics):
            self.record_stt_metrics(m)
            return
        if isinstance(m, EOUMetrics):
            self.record_eou_metrics(m)
            return

        # Case-insensitive fallback for duck-typed or custom usage metrics
        metrics_type = str(getattr(m, "type", m.__class__.__name__)).lower()
        if "llm" in metrics_type:
            self.record_llm_metrics(m)
        elif "realtime" in metrics_type:
            self.record_realtime_metrics(m)
        elif "interruption" in metrics_type:
            self.record_interruption_metrics(m)
        elif "tts" in metrics_type:
            self.record_tts_metrics(m)
        elif "stt" in metrics_type:
            self.record_stt_metrics(m)
        elif "eou" in metrics_type:
            self.record_eou_metrics(m)
        elif "usage" in metrics_type:
            self.record_session_usage(m)
        else:
            logger.debug("Ignored unsupported metric type: %s", metrics_type)

    def record_llm_metrics(self, m: LLMMetrics | Any) -> None:
        """Emits a PostHog AI Observability ($ai_generation) event from LLMMetrics."""
        try:
            raw_in: Any = getattr(m, "prompt_tokens", None)
            if raw_in is None:
                raw_in = getattr(m, "input_tokens", 0)
            input_tokens = int(raw_in) if raw_in is not None else 0
        except (ValueError, TypeError):
            input_tokens = 0

        try:
            raw_out: Any = getattr(m, "completion_tokens", None)
            if raw_out is None:
                raw_out = getattr(m, "output_tokens", 0)
            output_tokens = int(raw_out) if raw_out is not None else 0
        except (ValueError, TypeError):
            output_tokens = 0

        try:
            duration = float(getattr(m, "duration", getattr(m, "latency", 0.0)))
        except (ValueError, TypeError):
            duration = 0.0

        try:
            raw_ttft: Any = getattr(m, "ttft", None)
            if raw_ttft is None:
                raw_ttft = getattr(m, "time_to_first_token", 0.0)
            ttft = float(raw_ttft) if raw_ttft is not None else 0.0
        except (ValueError, TypeError):
            ttft = 0.0

        model, provider = _extract_model_and_provider(m)
        cancelled = bool(getattr(m, "cancelled", False))

        raw_tps = getattr(m, "tokens_per_second", None)
        if isinstance(raw_tps, (int, float)):
            tps = float(raw_tps)
        else:
            tps = (output_tokens / duration) if (duration > 0 and output_tokens > 0) else 0.0

        request_id = getattr(m, "request_id", None)
        trace_id = (
            request_id
            if isinstance(request_id, str) and request_id
            else f"req_{int(time.time() * 1000)}"
        )

        properties: dict[str, Any] = {
            "$session_id": self.session_id,
            "$ai_trace_id": trace_id,
            "$ai_model": model,
            "$ai_provider": provider,
            "$ai_input_tokens": input_tokens,
            "$ai_output_tokens": output_tokens,
            "$ai_latency": round(duration, 4),
            "$ai_time_to_first_token": round(ttft, 4),
            "tokens_per_second": round(tps, 2),
            "cancelled": cancelled,
        }

        cached_tokens = getattr(m, "prompt_cached_tokens", 0)
        if isinstance(cached_tokens, int) and cached_tokens > 0:
            properties["$ai_cache_read_input_tokens"] = cached_tokens

        reasoning_tokens = getattr(m, "reasoning_tokens", 0)
        if isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
            properties["$ai_reasoning_tokens"] = reasoning_tokens

        # Capture prompt and output text if available (safely checking real string/collection types)
        raw_prompt = None
        for attr in ("prompt", "input", "$ai_input"):
            val = getattr(m, attr, None)
            if isinstance(val, (str, list, dict)):
                raw_prompt = val
                break
        if raw_prompt is not None:
            properties["$ai_input"] = str(raw_prompt)

        raw_completion = None
        for attr in ("completion", "output", "$ai_output_choices"):
            val = getattr(m, attr, None)
            if isinstance(val, (str, list, dict)):
                raw_completion = val
                break
        if raw_completion is not None:
            if isinstance(raw_completion, list):
                properties["$ai_output_choices"] = raw_completion
            else:
                properties["$ai_output_choices"] = [{"content": str(raw_completion)}]

        # Apply PII redaction if configured
        properties = self.redact_properties(properties)

        self._capture("$ai_generation", properties)

    def record_realtime_metrics(self, m: RealtimeModelMetrics | Any) -> None:
        """Emits a PostHog AI Observability ($ai_generation) event from RealtimeModelMetrics."""
        model, provider = _extract_model_and_provider(m)
        input_tokens = int(getattr(m, "input_tokens", 0) or 0)
        output_tokens = int(getattr(m, "output_tokens", 0) or 0)
        duration = float(getattr(m, "duration", 0.0) or 0.0)
        ttft = float(getattr(m, "ttft", -1.0))
        session_duration = float(getattr(m, "session_duration", 0.0) or 0.0)
        cancelled = bool(getattr(m, "cancelled", False))

        request_id = getattr(m, "request_id", None)
        trace_id = (
            request_id
            if isinstance(request_id, str) and request_id
            else f"rt_{int(time.time() * 1000)}"
        )

        properties: dict[str, Any] = {
            "$session_id": self.session_id,
            "$ai_trace_id": trace_id,
            "$ai_model": model,
            "$ai_provider": provider,
            "$ai_input_tokens": input_tokens,
            "$ai_output_tokens": output_tokens,
            "$ai_latency": round(duration, 4),
            "$ai_time_to_first_token": round(ttft, 4),
            "session_duration": round(session_duration, 4),
            "realtime": True,
            "cancelled": cancelled,
        }

        self._capture("$ai_generation", properties)

    def record_interruption_metrics(self, m: InterruptionMetrics | Any) -> None:
        """Records conversational interruption detection metrics."""
        properties: dict[str, Any] = {
            "$session_id": self.session_id,
            "timestamp": getattr(m, "timestamp", time.time()),
            "total_duration": round(float(getattr(m, "total_duration", 0.0) or 0.0), 4),
            "prediction_duration": round(float(getattr(m, "prediction_duration", 0.0) or 0.0), 4),
            "detection_delay": round(float(getattr(m, "detection_delay", 0.0) or 0.0), 4),
            "num_interruptions": int(getattr(m, "num_interruptions", 0) or 0),
            "num_backchannels": int(getattr(m, "num_backchannels", 0) or 0),
            "num_requests": int(getattr(m, "num_requests", 0) or 0),
        }

        self._capture("voice_agent_interrupted", properties)

    def record_tts_metrics(self, m: TTSMetrics | Any) -> None:
        """Records Text-to-Speech synthesis latency waterfall metrics (TTFB, duration)."""
        model, provider = _extract_model_and_provider(m)
        properties = {
            "$session_id": self.session_id,
            "tts_ttfb": round(float(getattr(m, "ttfb", 0.0) or 0.0), 4),
            "tts_duration": round(float(getattr(m, "duration", 0.0) or 0.0), 4),
            "audio_duration": round(float(getattr(m, "audio_duration", 0.0) or 0.0), 4),
            "characters_count": int(getattr(m, "characters_count", 0) or 0),
            "tts_model": model,
            "tts_provider": provider,
            "cancelled": bool(getattr(m, "cancelled", False)),
        }

        self._capture("voice_agent_tts_latency", properties)

    def record_stt_metrics(self, m: STTMetrics | Any) -> None:
        """Records Speech-to-Text transcription latency metrics."""
        model, provider = _extract_model_and_provider(m)
        properties = {
            "$session_id": self.session_id,
            "stt_duration": round(float(getattr(m, "duration", 0.0) or 0.0), 4),
            "audio_duration": round(float(getattr(m, "audio_duration", 0.0) or 0.0), 4),
            "stt_model": model,
            "stt_provider": provider,
            "streamed": bool(getattr(m, "streamed", True)),
        }

        self._capture("voice_agent_stt_latency", properties)

    def record_eou_metrics(self, m: EOUMetrics | Any) -> None:
        """Records End-of-Utterance (endpointing) conversational turn transition delay."""
        properties = {
            "$session_id": self.session_id,
            "eou_delay": round(float(getattr(m, "end_of_utterance_delay", 0.0) or 0.0), 4),
            "transcription_delay": round(float(getattr(m, "transcription_delay", 0.0) or 0.0), 4),
            "turn_completed_delay": round(
                float(getattr(m, "on_user_turn_completed_delay", 0.0) or 0.0), 4
            ),
        }

        self._capture("voice_agent_endpointing_delay", properties)

    def record_session_usage(self, m: Any) -> None:
        """Records cumulative session resource, token usage, and session report summary."""
        model_usage = getattr(m, "model_usage", None)
        if model_usage and isinstance(model_usage, list):
            input_tokens = sum(getattr(u, "input_tokens", 0) for u in model_usage)
            output_tokens = sum(getattr(u, "output_tokens", 0) for u in model_usage)
            total_tokens = input_tokens + output_tokens
        else:
            raw_input = getattr(m, "input_tokens", 0)
            raw_output = getattr(m, "output_tokens", 0)
            input_tokens = raw_input if isinstance(raw_input, (int, float)) else 0
            output_tokens = raw_output if isinstance(raw_output, (int, float)) else 0
            raw_total = getattr(m, "total_tokens", None)
            total_tokens = (
                raw_total if isinstance(raw_total, (int, float)) else (input_tokens + output_tokens)
            )

        # Duration resolution
        raw_dur = getattr(m, "duration", None)
        if isinstance(raw_dur, (int, float)):
            duration = float(raw_dur)
        else:
            started_at = getattr(m, "started_at", None)
            timestamp = getattr(m, "timestamp", None)
            if isinstance(started_at, (int, float)) and isinstance(timestamp, (int, float)):
                duration = round(timestamp - started_at, 3)
            else:
                raw_audio_dur = getattr(m, "audio_duration", 0.0)
                duration = float(raw_audio_dur) if isinstance(raw_audio_dur, (int, float)) else 0.0

        # Conversation turns / messages count (LiveKit 1.x ChatContext uses .items)
        chat_history = getattr(m, "chat_history", None)
        turns_count = 0
        if chat_history is not None:
            items = getattr(chat_history, "items", None)
            if isinstance(items, list):
                message_items = [i for i in items if getattr(i, "type", None) == "message"]
                turns_count = len(message_items) if message_items else len(items)
            else:
                messages = getattr(chat_history, "messages", None)
                if isinstance(messages, list):
                    turns_count = len(messages)

        properties: dict[str, Any] = {
            "$session_id": self.session_id,
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "duration": duration,
            "audio_duration": getattr(m, "audio_duration", duration),
            "turns_count": turns_count,
        }

        job_id = getattr(m, "job_id", None)
        if isinstance(job_id, str):
            properties["job_id"] = job_id
        room = getattr(m, "room", None)
        if isinstance(room, str):
            properties["livekit_room"] = room

        self._capture("voice_session_completed", properties)

    def _emit_session_completed_if_needed(self) -> None:
        """Generates a SessionReport and emits voice_session_completed if not already emitted."""
        if self._session_completed_emitted:
            return

        if self._job_ctx is not None and hasattr(self._job_ctx, "make_session_report"):
            try:
                report = self._job_ctx.make_session_report(self._session)
                self.record_session_usage(report)
                self._session_completed_emitted = True
            except Exception as e:
                logger.warning("Could not generate session report", exc_info=e)

    def on_session_close(self, event: CloseEvent | Any = None) -> None:
        """Flushes remaining events and emits session summary when the agent session closes."""
        logger.debug("Session closed, generating report and flushing events")
        self._emit_session_completed_if_needed()
        self.flush()

    async def on_shutdown(self, reason: str | None = None) -> None:
        """Flushes remaining events and shuts down owned client when the LiveKit job shuts down."""
        logger.debug("Shutdown callback triggered (reason=%s), flushing events", reason)
        self._emit_session_completed_if_needed()
        await asyncio.to_thread(self.shutdown)

    def flush(self) -> None:
        """Flushes queued events to PostHog without stopping the background consumer."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.warning("Failed to flush PostHog client", exc_info=e)

    def shutdown(self) -> None:
        """Flushes remaining events and stops the background consumer if owned by this observer."""
        if self.client:
            try:
                if self._owns_client and hasattr(self.client, "shutdown"):
                    self.client.shutdown()
                else:
                    self.client.flush()
            except Exception as e:
                logger.warning("Failed to shut down PostHog client", exc_info=e)


# Idiomatic LiveKit alias
Observer = PostHogAgentObserver


def observe(
    session: AgentSession[Any] | Any,
    api_key: str | None = None,
    host: str | None = None,
    session_id: str | None = None,
    project_id: str | None = None,
    job_ctx: JobContext | Any | None = None,
    distinct_id: str | None = None,
    distinct_id_strategy: str = DISTINCT_ID_STRATEGY_SESSION_ID,
    distinct_id_metadata_key: str = "user_id",
    resolve_distinct_id: Callable[[Any, Any], str | None] | None = None,
    redact_pii: bool = False,
    redact_patterns: Sequence[tuple[re.Pattern[str] | str, str]] | None = None,
    custom_redactor: Callable[[str], str] | None = None,
    sampling_rate: float = 1.0,
    sampling_key: str = "distinct_id",
    auto_identify: bool = False,
    identify_allowlist: Sequence[str] | None = None,
    hash_sensitive_keys: bool = True,
    flush_at: int = 10,
    client: Any | None = None,
) -> PostHogAgentObserver:
    """Convenience helper to initialize a PostHogAgentObserver and immediately attach it
    to an active LiveKit AgentSession.
    """
    observer = PostHogAgentObserver(
        api_key=api_key,
        host=host,
        session_id=session_id,
        project_id=project_id,
        distinct_id=distinct_id,
        distinct_id_strategy=distinct_id_strategy,
        distinct_id_metadata_key=distinct_id_metadata_key,
        resolve_distinct_id=resolve_distinct_id,
        redact_pii=redact_pii,
        redact_patterns=redact_patterns,
        custom_redactor=custom_redactor,
        sampling_rate=sampling_rate,
        sampling_key=sampling_key,
        auto_identify=auto_identify,
        identify_allowlist=identify_allowlist,
        hash_sensitive_keys=hash_sensitive_keys,
        flush_at=flush_at,
        client=client,
    )
    observer.attach_to_session(session, job_ctx=job_ctx)
    return observer
