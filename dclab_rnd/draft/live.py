"""A reply shown on the page while it is written (2026-12-08).

One ``Live`` is one bubble (or one card) on the Home page: the model's words go to it as ``token`` events under one id,
in pieces of ``CHUNK`` characters, not one by one, because every event is a line of the draft's event log that a page
which reconnects replays. The message finally said takes the same id (``take``) and replaces the bubble; a bubble
nobody took is dropped. What is shown live is a draft: code checks the words afterwards, and only what it keeps stays.

The rules-first Home streamed first (``HomeAgent.complete``); the lead agent and the no-data architect use the same
events, so the page has one way to draw them.
"""

from __future__ import annotations

import secrets
from typing import Any, Optional

CHUNK = 48  # characters per streamed ``token`` event


class Live:
    def __init__(self, store: Any, draft_id: str, kind: str = "text", title: str = "") -> None:
        self.store, self.draft_id, self.kind, self.title = store, draft_id, kind, title
        self.id = "m" + secrets.token_hex(5)
        self._buffer: list[str] = []
        self.sent = False  # a piece reached the page
        self._taken = False
        self._gap = False
        self._shown = ""  # every character written so far, the paragraph breaks between replies included
        self._mark = 0  # where the reply being written starts in it

    def _emit(self, data: dict[str, Any]) -> None:
        try:
            self.store.emit(self.draft_id, "token", {"id": self.id, **data})
        except Exception:  # noqa: BLE001 - a progress line never stops the turn
            pass

    def write(self, delta: str) -> None:
        if not delta or self._taken:
            return
        if self._gap and self._shown.strip():  # a later reply of the same turn: a new paragraph of the same bubble
            self._buffer.append("\n\n")
            self._shown += "\n\n"
        self._gap = False
        self._buffer.append(str(delta))
        self._shown += str(delta)
        self.flush()

    def flush(self, force: bool = False) -> None:
        if self._buffer and (force or sum(map(len, self._buffer)) >= CHUNK):
            extra = {} if self.kind == "text" else {"kind": self.kind, **({"title": self.title} if self.title else {})}
            self._emit({"delta": "".join(self._buffer), **extra})
            self._buffer.clear()
            self.sent = True

    def gap(self) -> None:
        """The reply ended; what the next one writes starts a new paragraph."""
        self.flush(True)
        self._gap = True
        self._mark = len(self._shown)

    def reset(self) -> None:
        """What was shown is being written again from its start (the architect's one repair): the page empties the bubble."""
        self._buffer.clear()
        if self.sent:
            self._emit({"reset": True, **({} if self.kind == "text" else {"kind": self.kind})})
        self._gap, self._shown, self._mark = False, "", 0

    def settle(self, text: Any) -> None:
        """The reply as its transport returned it. Where that is not what was streamed (tool calls or thinking a model
        wrote as text are taken out after the stream; a stream cut midway was asked again whole), the bubble shows the
        reply as returned, under the earlier replies of the turn: never a call's JSON left on the page."""
        text = str(text or "").strip()
        if self._taken or self._shown[self._mark:].strip() == text:
            return
        before = self._shown[:self._mark].rstrip()
        self.reset()
        whole = before + ("\n\n" if before and text else "") + text
        if whole:
            self._buffer.append(whole)
            self._shown = whole
            self.flush(True)
        self._mark = len(before)

    def take(self) -> Optional[str]:
        """The id for the message that replaces the bubble, or None when nothing was shown. Taken once."""
        self.flush(True)
        if self._taken or not self.sent:
            return None
        self._taken = True
        return self.id

    def drop(self) -> None:
        """The bubble goes when no message took its place (tool calls only, a failure, a build that speaks for itself)."""
        self._buffer.clear()
        if self.sent and not self._taken:
            self._emit({"drop": True})
        self._taken = True
