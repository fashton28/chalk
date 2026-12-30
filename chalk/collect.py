"""Collect your own handwriting on an iPad.

    uv run python -m chalk.collect

Prints a link to open on any device on the same Wi-Fi. Writing is saved to data/mine/, one file per prompt, and stays on
this computer. The link contains a random key, so nobody else on the network can open the page or save anything.
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 5_000_000


def load_prompts() -> list[dict]:
    return json.loads((ROOT / "collect/prompts.json").read_text())


def check(piece: dict, prompts: dict[str, dict]) -> dict:
    """The piece as it will be saved. Raises ValueError, KeyError or TypeError if anything about it is off."""
    prompt = prompts[piece["id"]]
    strokes = [[[float(v) for v in point] for point in stroke] for stroke in piece["strokes"]]
    if not strokes or not all(strokes) or any(len(point) != 4 for stroke in strokes for point in stroke):
        raise ValueError("every stroke needs points of x, y, time and pressure")
    numbers = {name: float(piece[name]) for name in ("width", "height", "baseline")}
    if not all(map(math.isfinite, [*numbers.values(), *(v for s in strokes for p in s for v in p)])):
        raise ValueError("coordinates must be finite")
    return {"id": prompt["id"], "kind": prompt["kind"], "text": prompt["text"], **numbers, "strokes": strokes}


def make_server(address: tuple[str, int], key: str, out: Path) -> ThreadingHTTPServer:
    prompts = {p["id"]: p for p in load_prompts()}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes = b"", kind: str = "text/plain") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def page(self) -> str | None:
            """What was asked for, if the key is right."""
            _, given, *rest = self.path.split("?")[0].split("/")
            right = secrets.compare_digest(given.encode(), key.encode())
            return "/".join(rest) if right and rest else None

        def do_GET(self) -> None:
            page = self.page()
            if page == "":
                self.reply(200, (ROOT / "collect/index.html").read_bytes(), "text/html")
            elif page == "prompts":
                listed = [{**p, "done": (out / f"{p['id']}.json").exists()} for p in prompts.values()]
                self.reply(200, json.dumps(listed).encode(), "application/json")
            else:
                self.reply(404)

        def do_POST(self) -> None:
            if self.page() != "piece":
                return self.reply(404)
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BYTES:
                return self.reply(413)
            try:
                piece = check(json.loads(self.rfile.read(length)), prompts)
            except (ValueError, KeyError, TypeError):
                return self.reply(400, b"that is not a piece of writing")
            out.mkdir(parents=True, exist_ok=True)
            unfinished = out / f"{piece['id']}.tmp"
            unfinished.write_text(json.dumps(piece))
            unfinished.replace(out / f"{piece['id']}.json")
            print(f"saved {piece['id']}: {piece['text']}", flush=True)
            self.reply(204)

        def log_message(self, *_) -> None:
            """Requests are not logged, because their addresses contain the key."""

    return ThreadingHTTPServer(address, Handler)


def wifi_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # sends nothing, it only makes the system choose a network
        return s.getsockname()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--out", type=Path, default=ROOT / "data/mine")
    args = parser.parse_args()
    key = secrets.token_urlsafe(9)
    server = make_server(("0.0.0.0", args.port), key, args.out)
    print(f"Open this on your iPad (same Wi-Fi):\n\n    http://{wifi_address()}:{args.port}/{key}/\n", flush=True)
    print("Press Ctrl+C when you are finished.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
