"""Settings and switch for Home intelligence (task T4)."""

from __future__ import annotations

import os

FLAG = "DCLAB_HOME_INTELLIGENCE"
MAX_CALLS_A_CASE = 2
ROLE_TOKENS = 3000
PURPOSE = "case_intelligence"
PROMPT = "case_intelligence"


def mode() -> str:
    """Return ``'off'``, ``'tools'``, or ``'roles'`` from ``DCLAB_HOME_INTELLIGENCE``."""
    raw = os.environ.get(FLAG, "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return "off"
    if raw == "tools":
        return "tools"
    if raw in ("1", "on", "roles", "true", "yes"):
        return "roles"
    return "off"
