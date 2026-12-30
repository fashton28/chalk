"""Type something, or ask a question, and get it back in handwriting, on a page in your browser.

    uv run python -m chalk.studio

The page only works on this computer. What you type may be sent to Tinker while you type, because the models run there,
and nowhere else.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chalk.answer import NoAnswerError
from chalk.model import ROOT
from chalk.write import MAX_TEXT, split

ATTEMPTS = {"quick": 4, "best": 16}
FILES = {
    "/": ("index.html", "text/html"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/studio.css": ("studio.css", "text/css"),
}


def make_server(address: tuple[str, int], writer, tutor) -> ThreadingHTTPServer:
    listed = [{"id": hand.id, "name": hand.name, "strokes": hand.preview()} for hand in writer.hands.values()]
    previews = json.dumps(listed).encode()

    class Handler(BaseHTTPRequestHandler):
        def begin(self, status: int, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def answer(self, status: int, message: str) -> None:
            self.begin(status, "text/plain")
            self.wfile.write(message.encode())

        def local(self) -> bool:
            """Other websites open in the same browser must not be able to use this page."""
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self) -> None:
            if self.local() and self.path == "/hands":
                self.begin(200, "application/json")
                return self.wfile.write(previews)
            if not self.local() or self.path not in FILES:
                return self.answer(404, "not found")
            name, kind = FILES[self.path]
            self.begin(200, kind)
            self.wfile.write((ROOT / "studio" / name).read_bytes())

        def do_POST(self) -> None:
            # Browsers do not let another site send this content type without asking first, and we never agree.
            pages = {"/write": self.write, "/prepare": self.prepare, "/prefer": self.prefer, "/ask": self.ask}
            if not self.local() or self.path not in pages or self.headers.get("Content-Type") != "application/json":
                return self.answer(404, "not found")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                asked = json.loads(self.rfile.read(length)) if 0 < length < 20 * MAX_TEXT else {}
                hand, text = writer.hands[asked["hand"]], asked["text"]
                if len(text) > MAX_TEXT:
                    return self.answer(400, f"That is too long. The limit is {MAX_TEXT:,} characters.")
                pages[self.path](hand, text, asked)
            except (ValueError, KeyError, TypeError, AttributeError):
                self.answer(400, "That request could not be read.")

        def prepare(self, hand, text: str, asked: dict) -> None:
            writer.prepare(hand, split(text), ATTEMPTS[asked["quality"]])
            self.answer(202, "started")

        def prefer(self, hand, text: str, asked: dict) -> None:
            writer.prefer(hand, asked["kind"], text, asked["id"])
            self.answer(200, "remembered")

        def ask(self, hand, text: str, asked: dict) -> None:
            if not text.strip():
                return self.answer(400, "Type a question first.")
            try:
                answer = tutor.answer(text)
            except NoAnswerError:
                return self.answer(422, "No answer came out of that. Try a smaller question.")
            except Exception as error:
                print(f"answering failed: {type(error).__name__}: {error}", flush=True)
                return self.answer(502, "The model could not be reached. Check your connection and try again.")
            if len(answer) > MAX_TEXT:
                return self.answer(422, "The answer is too long for one page. Try a smaller question.")
            self.answer(200, answer)

        def write(self, hand, text: str, asked: dict) -> None:
            count, items = ATTEMPTS[asked["quality"]], split(text)
            if not items:
                return self.answer(400, "Type something to write first.")
            self.begin(200, "application/x-ndjson")
            try:
                self.send({"items": [asdict(item) for item in items], "gaps": hand.gaps})
                for word in writer.write(hand, items, count):
                    self.send(word)
                self.send({"done": True})
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page was closed or the writing was stopped
            except Exception as error:
                print(f"writing failed: {type(error).__name__}: {error}", flush=True)
                self.send({"error": "The model could not be reached. Check your connection and try again."})

        def send(self, line: dict) -> None:
            self.wfile.write(json.dumps(line).encode() + b"\n")
            self.wfile.flush()

        def log_message(self, *_) -> None:
            """Requests are not logged."""

    return ThreadingHTTPServer(address, Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="big", help="which trained model to use")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    from chalk.answer import Tutor
    from chalk.write import Writer

    print("Getting ready, this takes a few seconds...", flush=True)
    server = make_server(("127.0.0.1", args.port), Writer(args.run), Tutor())
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Ready: {url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
