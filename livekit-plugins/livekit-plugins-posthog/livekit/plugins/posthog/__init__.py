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

"""PostHog plugin for LiveKit Agents.

Provides AI Observability ($ai_generation), voice latency waterfalls, feature flags,
and HogQL Query API function tools for LiveKit Agents.
"""

from livekit.agents import Plugin

from ._doctor import DoctorCheck, DoctorReport, doctor, doctor_json
from .feature_flags import FeatureFlags, PostHogFeatureFlags
from .log import logger
from .models import PostHogQueryResult
from .observer import (
    DISTINCT_ID_STRATEGY_CUSTOM,
    DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY,
    DISTINCT_ID_STRATEGY_PARTICIPANT_METADATA,
    DISTINCT_ID_STRATEGY_ROOM_NAME,
    DISTINCT_ID_STRATEGY_SESSION_ID,
    Observer,
    PostHogAgentObserver,
    observe,
)
from .tools import PostHogQueryTools, Tools
from .version import __version__

__all__ = [
    "Observer",
    "PostHogAgentObserver",
    "observe",
    "Tools",
    "PostHogQueryTools",
    "PostHogQueryResult",
    "FeatureFlags",
    "PostHogFeatureFlags",
    "doctor",
    "doctor_json",
    "DoctorCheck",
    "DoctorReport",
    "DISTINCT_ID_STRATEGY_SESSION_ID",
    "DISTINCT_ID_STRATEGY_PARTICIPANT_IDENTITY",
    "DISTINCT_ID_STRATEGY_ROOM_NAME",
    "DISTINCT_ID_STRATEGY_PARTICIPANT_METADATA",
    "DISTINCT_ID_STRATEGY_CUSTOM",
    "__version__",
]


class PostHogPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(PostHogPlugin())

_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]
__pdoc__ = {}
for n in NOT_IN_ALL:
    __pdoc__[n] = False
