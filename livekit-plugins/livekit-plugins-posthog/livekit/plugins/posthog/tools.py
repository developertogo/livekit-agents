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

"""LiveKit function tools backed by PostHog's official Query API."""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.parse
from types import TracebackType
from typing import Any

import aiohttp

from livekit.agents.llm import function_tool

from .log import logger
from .models import PostHogQueryResult

_TIMEFRAME_INTERVALS: dict[str, str] = {
    "1h": "1 HOUR",
    "6h": "6 HOUR",
    "24h": "24 HOUR",
    "7d": "7 DAY",
    "30d": "30 DAY",
}


def _normalize_query_host(host: str) -> str:
    """Converts PostHog ingestion hostnames (us.i/eu.i) to Query API app hostnames."""
    clean = host.rstrip("/")
    for ingest, app in (
        ("://us.i.posthog.com", "://us.posthog.com"),
        ("://eu.i.posthog.com", "://eu.posthog.com"),
    ):
        if clean.endswith(ingest):
            return clean[: -len(ingest)] + app
    return clean


class PostHogQueryTools:
    """Function tool suite that queries PostHog's official Query API (HogQL).

    Requires a PostHog Personal API Key (``POSTHOG_PERSONAL_API_KEY``) with
    ``query:read`` scope and a Project ID (``POSTHOG_PROJECT_ID``).
    """

    def __init__(
        self,
        *,
        personal_api_key: str | None = None,
        project_id: str | None = None,
        host: str | None = None,
        livekit_room: Any | None = None,
        timeout_seconds: float = 15.0,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.personal_api_key = personal_api_key or os.getenv("POSTHOG_PERSONAL_API_KEY")
        self.project_id = project_id or os.getenv("POSTHOG_PROJECT_ID")
        self.host = _normalize_query_host(
            host or os.getenv("POSTHOG_HOST") or "https://us.posthog.com"
        )
        self.livekit_room = livekit_room
        self.timeout_seconds = timeout_seconds

        self._http_session = http_session
        self._owns_session = http_session is None
        self._tasks: set[asyncio.Task[Any]] = set()

        self.query_hogql_tool = function_tool(self._query_hogql_impl, name="query_hogql")
        self.query_event_counts_tool = function_tool(
            self._query_event_counts_impl, name="query_event_counts"
        )
        self.query_errors_tool = function_tool(self._query_errors_impl, name="query_errors")

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            self._http_session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._http_session

    async def aclose(self) -> None:
        """Close the underlying aiohttp session if owned by this instance."""
        if self._owns_session and self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()

    async def __aenter__(self) -> PostHogQueryTools:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def execute_hogql(self, query: str) -> PostHogQueryResult:
        """Execute a HogQL query against PostHog's ``/api/projects/{id}/query/`` endpoint."""
        if not self.personal_api_key:
            raise ValueError("POSTHOG_PERSONAL_API_KEY is required to query the PostHog Query API.")
        if not self.project_id or not self.project_id.strip():
            raise ValueError("POSTHOG_PROJECT_ID is required to query the PostHog Query API.")

        encoded_project_id = urllib.parse.quote(self.project_id.strip(), safe="")
        url = f"{self.host}/api/projects/{encoded_project_id}/query/"
        headers = {
            "Authorization": f"Bearer {self.personal_api_key}",
            "Content-Type": "application/json",
        }
        payload = {"query": {"kind": "HogQLQuery", "query": query}}

        session = self._ensure_session()
        async with session.post(url, headers=headers, json=payload) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"PostHog Query API error (status={resp.status}): {body[:300]}")
            data = await resp.json()

        return PostHogQueryResult(
            columns=list(data.get("columns") or []),
            results=list(data.get("results") or []),
            has_more=bool(data.get("hasMore", False)),
            hogql=data.get("hogql"),
        )

    async def _query_hogql_impl(self, query: str) -> str:
        """Execute a read-only HogQL query against PostHog and return a concise summary."""
        if not query or not query.strip():
            return "Query cannot be empty."

        try:
            result = await self.execute_hogql(query.strip())
        except Exception as exc:
            logger.warning("PostHog HogQL query failed", exc_info=exc)
            return f"Unable to run PostHog query: {exc}"

        self._publish_data_packet(
            {
                "type": "posthog_query_result",
                "tool": "query_hogql",
                "columns": result.columns,
                "rows": result.results[:25],
                "timestamp": int(time.time()),
            }
        )
        return self._format_result_summary(result)

    async def _query_event_counts_impl(self, timeframe: str = "24h", limit: int = 10) -> str:
        """Query top PostHog event counts over a timeframe (1h, 6h, 24h, 7d, 30d)."""
        interval = _TIMEFRAME_INTERVALS.get(timeframe.lower())
        if interval is None:
            valid = ", ".join(_TIMEFRAME_INTERVALS.keys())
            return f"Unsupported timeframe '{timeframe}'. Choose one of: {valid}."

        clamped_limit = max(1, min(int(limit), 100))
        hogql = (
            "SELECT event, count() AS total "
            "FROM events "
            f"WHERE timestamp >= now() - INTERVAL {interval} "
            "GROUP BY event "
            "ORDER BY total DESC "
            f"LIMIT {clamped_limit}"
        )

        try:
            result = await self.execute_hogql(hogql)
        except Exception as exc:
            logger.warning("PostHog event counts query failed", exc_info=exc)
            return f"Unable to query PostHog event counts: {exc}"

        self._publish_data_packet(
            {
                "type": "posthog_query_result",
                "tool": "query_event_counts",
                "timeframe": timeframe,
                "columns": result.columns,
                "rows": result.results,
                "timestamp": int(time.time()),
            }
        )
        return self._format_result_summary(result, prefix=f"Top events ({timeframe})")

    async def _query_errors_impl(self, timeframe: str = "24h", limit: int = 10) -> str:
        """Query top PostHog ``$exception`` errors over a timeframe (1h, 6h, 24h, 7d, 30d)."""
        interval = _TIMEFRAME_INTERVALS.get(timeframe.lower())
        if interval is None:
            valid = ", ".join(_TIMEFRAME_INTERVALS.keys())
            return f"Unsupported timeframe '{timeframe}'. Choose one of: {valid}."

        clamped_limit = max(1, min(int(limit), 100))
        hogql = (
            "SELECT properties.$exception_type AS exception_type, count() AS occurrences "
            "FROM events "
            f"WHERE event = '$exception' AND timestamp >= now() - INTERVAL {interval} "
            "GROUP BY exception_type "
            "ORDER BY occurrences DESC "
            f"LIMIT {clamped_limit}"
        )

        try:
            result = await self.execute_hogql(hogql)
        except Exception as exc:
            logger.warning("PostHog error query failed", exc_info=exc)
            return f"Unable to query PostHog errors: {exc}"

        self._publish_data_packet(
            {
                "type": "posthog_query_result",
                "tool": "query_errors",
                "timeframe": timeframe,
                "columns": result.columns,
                "rows": result.results,
                "timestamp": int(time.time()),
            }
        )
        return self._format_result_summary(result, prefix=f"Top exceptions ({timeframe})")

    @staticmethod
    def _format_result_summary(
        result: PostHogQueryResult,
        *,
        prefix: str = "Query result",
        max_rows: int = 5,
        max_chars: int = 2000,
    ) -> str:
        if not result.results:
            return f"{prefix}: no matching records found."

        summary_rows: list[str] = []
        for row in result.results[:max_rows]:
            if result.columns and len(result.columns) == len(row):
                pairs = ", ".join(
                    f"{col}={val}" for col, val in zip(result.columns, row, strict=False)
                )
                summary_rows.append(pairs)
            else:
                summary_rows.append(", ".join(str(val) for val in row))

        suffix = (
            f" (showing {max_rows} of {len(result.results)} rows)"
            if len(result.results) > max_rows
            else ""
        )
        summary = f"{prefix}: " + "; ".join(summary_rows) + suffix
        if len(summary) > max_chars:
            return summary[: max_chars - 3] + "..."
        return summary

    def _publish_data_packet(self, packet: dict[str, Any]) -> None:
        """Broadcasts structured query results over the LiveKit data channel when room is attached."""
        if not self.livekit_room or not hasattr(self.livekit_room, "local_participant"):
            return

        try:
            payload = json.dumps(packet).encode()
            loop = asyncio.get_running_loop()
            task = loop.create_task(
                self.livekit_room.local_participant.publish_data(
                    payload,
                    reliable=True,
                    topic="posthog-query-result",
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except Exception as exc:
            logger.debug(
                "Failed to publish PostHog query result over LiveKit data channel",
                exc_info=exc,
            )

    def get_tools(self) -> list[Any]:
        """Returns all LiveKit FunctionTools provided by this suite."""
        return [
            self.query_hogql_tool,
            self.query_event_counts_tool,
            self.query_errors_tool,
        ]

    @property
    def query_hogql(self) -> Any:
        return self.query_hogql_tool

    @property
    def query_event_counts(self) -> Any:
        return self.query_event_counts_tool

    @property
    def query_errors(self) -> Any:
        return self.query_errors_tool


# Idiomatic LiveKit alias
Tools = PostHogQueryTools
