"""Serve the local demo. No API key or provider response is served as a static asset."""

import argparse
import json
import os
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from dotenv import load_dotenv

from .cases import CASES
from .engine import Conflict, LiveAgents, ModelUnavailable, Room

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "docs/ui-demos/retention-simulation"
ASSETS = {
    p.name
    for p in STATIC.iterdir()
    if p.suffix in {".js", ".css", ".html", ".md", ".png"}
}


def handler(room, port):
    from mimetypes import guess_type

    lock = threading.Lock()
    address = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value, mime="application/json"):
            body = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != address:
                return self.reply(403, {"error": "Use the loopback demo address."})
            path = urlsplit(self.path).path
            if path == "/api/scenarios":
                return self.reply(
                    200,
                    {
                        "model": room.agents.model,
                        "cases": {k: asdict(v) for k, v in CASES.items()},
                    },
                )
            if path.startswith("/api/case/"):
                try:
                    return self.reply(200, room.read(str(UUID(path.rsplit("/", 1)[1]))))
                except (ValueError, FileNotFoundError):
                    return self.reply(404, {"error": "Case not found."})
            name = path.lstrip("/") or "ai-room.html"
            if name not in ASSETS:
                return self.reply(404, {"error": "Page not found."})
            self.reply(
                200, (STATIC / name).read_bytes(), guess_type(name)[0] or "text/plain"
            )

        def do_POST(self):
            if (
                self.headers.get("Host") != address
                or self.headers.get("Origin") != "http://" + address
            ):
                return self.reply(
                    403, {"error": "Open the local demo to make a decision."}
                )
            if (
                self.path != "/api/turn"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply(400, {"error": "Expected a demo turn."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size.")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise TypeError("Expected an object.")
                note = body.get("note", "")
                if not isinstance(note, str) or len(note) > 500:
                    raise ValueError("Use a note of up to 500 characters.")
                if not lock.acquire(blocking=False):
                    return self.reply(
                        409,
                        {
                            "error": "Another turn is running. Wait, then refresh the case."
                        },
                    )
                try:
                    case = (
                        room.create(body.get("scenario"), body.get("limit"), note)
                        if body.get("command") == "new"
                        else room.update(
                            body["id"],
                            body["revision"],
                            body["command"],
                            body.get("limit"),
                            note,
                            body.get("team"),
                        )
                    )
                finally:
                    lock.release()
            except Conflict as exc:
                return self.reply(409, {"error": str(exc)})
            except (KeyError, ValueError, TypeError, FileNotFoundError):
                return self.reply(
                    400, {"error": "Invalid scenario, case, limit or turn."}
                )
            except ModelUnavailable as exc:
                return self.reply(503, {"error": str(exc)})
            except Exception:  # noqa: BLE001 — keep provider details out of the browser
                return self.reply(
                    500,
                    {
                        "error": "The turn failed before it could be confirmed. Refresh the case."
                    },
                )
            self.reply(200, case)

    return Handler


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8789)
    cli.add_argument("--home", type=Path, default=ROOT / "agent_runs/scenario-room")
    cli.add_argument("--cap-eur", type=float, default=0.25)
    args = cli.parse_args()
    if not 0 < args.cap_eur <= 5:
        cli.error("Choose a positive local demo cap of at most €5.")
    load_dotenv(ROOT / ".env")
    # Demo records always use the independent file store, including on PostgreSQL development machines.
    os.environ["DCLAB_DATABASE_URL"] = ""
    agents = LiveAgents(args.home, args.cap_eur)
    room = Room(args.home / "cases", agents)
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), handler(room, args.port)
    ) as http:
        print(f"Open http://127.0.0.1:{args.port}/ — {agents.model}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
