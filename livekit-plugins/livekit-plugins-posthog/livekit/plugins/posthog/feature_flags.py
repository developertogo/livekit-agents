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

"""PostHog Feature Flags & Dynamic Prompt Experimentation for LiveKit Agents."""

from __future__ import annotations

import os
from typing import Any

import posthog

from .log import logger


class PostHogFeatureFlags:
    """Client for evaluating PostHog feature flags, prompt experiments, and dynamic
    tool gates for LiveKit voice agents.
    """

    def __init__(
        self,
        api_key: str | None = None,
        host: str | None = None,
        client: Any | None = None,
        default_distinct_id: str = "agent-system",
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("POSTHOG_API_KEY")
        self.host = host or os.getenv("POSTHOG_HOST", "https://us.i.posthog.com")
        self.default_distinct_id = default_distinct_id

        if client is not None:
            self.client: Any | None = client
        elif self.api_key:
            try:
                posthog_cls: Any = getattr(posthog, "Posthog", None)
                if posthog_cls is not None:
                    self.client = posthog_cls(
                        project_api_key=self.api_key,
                        host=self.host,
                    )
                else:
                    self.client = None
            except Exception as e:
                logger.warning("Failed to initialize PostHog feature flags client", exc_info=e)
                self.client = None
        else:
            if api_key is None:
                logger.warning(
                    "POSTHOG_API_KEY is not set; PostHog feature flag evaluation disabled"
                )
            self.client = None

    def is_feature_enabled(
        self,
        key: str,
        distinct_id: str | None = None,
        default: bool = False,
        person_properties: dict[str, Any] | None = None,
    ) -> bool:
        """Evaluates whether a feature flag is enabled for the given distinct_id."""
        target_id = distinct_id or self.default_distinct_id
        if not self.client:
            return default

        try:
            evaluate_flags = getattr(self.client, "evaluate_flags", None)
            if callable(evaluate_flags):
                evaluated = evaluate_flags(
                    target_id,
                    person_properties=person_properties,
                    flag_keys=[key],
                )
                is_enabled = getattr(evaluated, "is_enabled", None)
                if callable(is_enabled):
                    res = is_enabled(key, default_value=default)
                    return bool(res) if res is not None else default

            val = self.client.get_feature_flag(
                key=key,
                distinct_id=target_id,
                person_properties=person_properties,
            )
            return bool(val) if val is not None else default
        except Exception as e:
            logger.debug("Error evaluating feature flag '%s'", key, exc_info=e)
            return default

    def get_feature_flag(
        self,
        key: str,
        distinct_id: str | None = None,
        default: Any = None,
        person_properties: dict[str, Any] | None = None,
    ) -> Any:
        """Retrieves the multivariate variant for a feature flag."""
        target_id = distinct_id or self.default_distinct_id
        if not self.client:
            return default

        try:
            evaluate_flags = getattr(self.client, "evaluate_flags", None)
            if callable(evaluate_flags):
                evaluated = evaluate_flags(
                    target_id,
                    person_properties=person_properties,
                    flag_keys=[key],
                )
                get_flag = getattr(evaluated, "get_flag", None)
                if callable(get_flag):
                    val = get_flag(key)
                    return val if val is not None else default

            val = self.client.get_feature_flag(
                key=key,
                distinct_id=target_id,
                person_properties=person_properties,
            )
            return val if val is not None else default
        except Exception as e:
            logger.debug("Error fetching feature flag '%s'", key, exc_info=e)
            return default

    def get_prompt_variant(
        self,
        key: str,
        fallback_prompt: str,
        distinct_id: str | None = None,
    ) -> str:
        """Retrieves a dynamic prompt instruction payload from a PostHog experiment flag."""
        target_id = distinct_id or self.default_distinct_id
        if not self.client:
            return fallback_prompt

        try:
            payload: Any = None
            evaluate_flags = getattr(self.client, "evaluate_flags", None)
            if callable(evaluate_flags):
                evaluated = evaluate_flags(target_id, flag_keys=[key])
                get_payload = getattr(evaluated, "get_flag_payload", None)
                if callable(get_payload):
                    payload = get_payload(key)

            if payload is None and hasattr(self.client, "get_feature_flag_payload"):
                payload = self.client.get_feature_flag_payload(key=key, distinct_id=target_id)

            if isinstance(payload, str) and payload.strip():
                return payload
            if isinstance(payload, dict) and "prompt" in payload:
                return str(payload["prompt"])
        except Exception as e:
            logger.debug("Error fetching prompt variant for '%s'", key, exc_info=e)

        return fallback_prompt


# Idiomatic LiveKit alias
FeatureFlags = PostHogFeatureFlags
