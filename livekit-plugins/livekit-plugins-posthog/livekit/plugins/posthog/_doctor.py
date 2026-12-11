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
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from .version import __version__


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    ok: bool
    message: str


@dataclass(frozen=True)
class DoctorReport:
    ok: bool
    host: str
    plugin_version: str
    checks: list[DoctorCheck]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "host": self.host,
            "plugin_version": self.plugin_version,
            "checks": [asdict(check) for check in self.checks],
        }


def doctor(
    api_key: str | None = None,
    *,
    host: str | None = None,
    personal_api_key: str | None = None,
    project_id: str | None = None,
    timeout_seconds: float = 5.0,
) -> DoctorReport:
    """Runs preflight diagnostics for the PostHog plugin."""
    checks: list[DoctorCheck] = []

    resolved_api_key = api_key if api_key is not None else os.getenv("POSTHOG_API_KEY")
    resolved_host = (host or os.getenv("POSTHOG_HOST") or "https://us.i.posthog.com").rstrip("/")
    resolved_personal_key = (
        personal_api_key if personal_api_key is not None else os.getenv("POSTHOG_PERSONAL_API_KEY")
    )
    resolved_project_id = project_id if project_id is not None else os.getenv("POSTHOG_PROJECT_ID")

    # 1. Project API key check
    has_key = bool(resolved_api_key and resolved_api_key.strip())
    is_valid_format = resolved_api_key is not None and (
        resolved_api_key.startswith("phc_") or len(resolved_api_key) >= 10
    )
    checks.append(
        DoctorCheck(
            name="api_key",
            ok=has_key,
            message="Valid PostHog project API key configured"
            if is_valid_format
            else ("API key present" if has_key else "Missing POSTHOG_API_KEY"),
        )
    )

    # 2. PostHog Client SDK availability
    try:
        import posthog  # noqa: F401

        has_posthog_sdk = True
        posthog_sdk_msg = "posthog Python SDK installed"
    except ImportError:
        has_posthog_sdk = False
        posthog_sdk_msg = "posthog Python SDK not installed (pip install posthog)"

    checks.append(
        DoctorCheck(
            name="posthog_sdk",
            ok=has_posthog_sdk,
            message=posthog_sdk_msg,
        )
    )

    # 3. Host Reachability
    if _running_in_event_loop():
        checks.append(
            DoctorCheck(
                name="host_reachability",
                ok=True,
                message="Skipped network probe inside active event loop",
            )
        )
    else:
        reachable, reachability_msg = _check_endpoint_reachability(
            endpoint=f"{resolved_host}/flags/?v=2",
            timeout_seconds=timeout_seconds,
        )
        checks.append(
            DoctorCheck(
                name="host_reachability",
                ok=reachable,
                message=reachability_msg,
            )
        )

    # 4. Query API configuration check (optional, only if personal API key is configured)
    if resolved_personal_key:
        has_project = bool(resolved_project_id and resolved_project_id.strip())
        checks.append(
            DoctorCheck(
                name="query_api_config",
                ok=has_project,
                message="POSTHOG_PERSONAL_API_KEY and POSTHOG_PROJECT_ID configured"
                if has_project
                else "POSTHOG_PERSONAL_API_KEY is set but POSTHOG_PROJECT_ID is missing",
            )
        )

    all_ok = all(c.ok for c in checks)
    return DoctorReport(
        ok=all_ok,
        host=resolved_host,
        plugin_version=__version__,
        checks=checks,
    )


def doctor_json(
    api_key: str | None = None,
    *,
    host: str | None = None,
    personal_api_key: str | None = None,
    project_id: str | None = None,
    timeout_seconds: float = 5.0,
) -> str:
    """Returns doctor report serialized as formatted JSON."""
    report = doctor(
        api_key=api_key,
        host=host,
        personal_api_key=personal_api_key,
        project_id=project_id,
        timeout_seconds=timeout_seconds,
    )
    return json.dumps(report.to_dict(), indent=2)


def _running_in_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _check_endpoint_reachability(
    *,
    endpoint: str,
    timeout_seconds: float,
) -> tuple[bool, str]:
    request = urllib.request.Request(
        endpoint,
        method="GET",
        headers={"User-Agent": f"livekit-plugins-posthog-doctor/{__version__}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
            status = response.status
            return status < 500, f"Endpoint reachable (status={status})"
    except urllib.error.HTTPError as exc:
        return exc.code < 500, f"Endpoint reachable (status={exc.code})"
    except urllib.error.URLError as exc:
        return False, f"Endpoint unreachable: {exc.reason}"
    except Exception as exc:
        return False, f"Connection error: {exc}"
