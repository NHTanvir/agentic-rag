import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as Block
from unittest import mock

from agentic_rag import Agent, Claude, Corpus, ModelError
from agentic_rag.agent import LAST_STEP, find_citations
from agentic_rag.cli import main

CORPUS = Corpus({"a.md": "# Refunds\n30 days.\nNo fees.", "b.md": "\n".join(f"line {n}" for n in range(1, 500))})


def call(name, **data):
    return Block(type="tool_use", id=f"id-{name}", name=name, input=data)


def say(text):
    return Block(type="text", text=text)


class Script:
    """Plays back fixed replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def turn(self, system, messages, tools, last):
        self.sent.append((list(messages), last))
        return Block(content=self.replies.pop(0))


class Loop(unittest.TestCase):
    def test_search_read_answer(self):
        thinking = Block(type="thinking", thinking="", signature="s")
        model = Script(
            [thinking, call("search", query="refunds"), call("read", path="b.md", start=10, end=12)],
            [say("30 days [a.md:2]. Also [b.md:10-12].")],
        )
        answer = Agent(CORPUS, model).ask("How long?")
        self.assertTrue(answer.verified)
        self.assertEqual([(s.tool, s.ok) for s in answer.steps], [("search", True), ("read", True)])
        question, reply, results = model.sent[1][0]
        self.assertIs(reply["content"][0], thinking)
        self.assertEqual([r["tool_use_id"] for r in results["content"]], ["id-search", "id-read"])
        self.assertIn("2| 30 days.", results["content"][0]["content"])

    def test_bad_calls_are_reported_to_claude(self):
        bad = [call("read", path="../etc/passwd", start=1, end=2), call("read", path="a.md"), call("delete")]
        model = Script(bad, [say("Not in the documents.")])
        answer = Agent(CORPUS, model).ask("?")
        self.assertEqual([s.ok for s in answer.steps], [False] * 3)
        self.assertTrue(all(r["is_error"] for r in model.sent[1][0][-1]["content"]))
        self.assertFalse(answer.verified)

    def test_stops_after_max_steps(self):
        model = Script(*[[call("list_files")]] * 2, [say("I could not find it.")])
        answer = Agent(CORPUS, model, max_steps=2).ask("?")
        self.assertEqual([last for _, last in model.sent], [False, False, True])
        self.assertEqual(model.sent[-1][0][-1]["content"][-1], {"type": "text", "text": LAST_STEP})
        self.assertEqual(answer.text, "I could not find it.")

    def test_read_is_limited(self):
        model = Script([call("read", path="b.md", start=1, end=499)], [say("[b.md:200] [b.md:201]")])
        self.assertEqual([c.seen for c in Agent(CORPUS, model).ask("?").citations], [True, False])


class Citations(unittest.TestCase):
    def test_find(self):
        found = find_citations("x [a.md:1-2; b.md:9] y [a.md:1–2] [link](c) [a.md:2-1] [a.md:1-99999999999]", {"a.md": {1, 2}})
        self.assertEqual(
            [(str(c), c.seen) for c in found],
            [("a.md:1-2", True), ("b.md:9-9", False), ("a.md:2-1", False), ("a.md:1-99999999999", False)],
        )


class FakeApi(BaseHTTPRequestHandler):
    """Stands in for the Claude API, so the real SDK is used in the tests."""

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(request)
        if len(request["messages"]) == 1:
            content = [{"type": "tool_use", "id": "t1", "name": "search", "input": {"query": "refunds"}}]
        else:
            content = [{"type": "text", "text": "30 days [a.md:2]."}]
        body = json.dumps({
            "id": "m", "type": "message", "role": "assistant", "model": "x", "content": content,
            "stop_reason": self.server.stop or "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }).encode()  # fmt: skip
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Sdk(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeApi)
        self.server.requests, self.server.stop = [], None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        url = f"http://127.0.0.1:{self.server.server_port}"
        patch = mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "test"})
        patch.start()
        self.addCleanup(patch.stop)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "a.md").write_text("# Refunds\n30 days.")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["ask", folder, "How long?", "--trace"])
        self.assertEqual((code, out.getvalue()), (0, "30 days [a.md:2].\n"), err.getvalue())
        self.assertIn("search(query='refunds')", err.getvalue())
        first, second = self.server.requests
        self.assertEqual((first["model"], first["fallbacks"]), ("claude-opus-5-5", "default"))
        self.assertEqual(second["messages"][1]["content"][0]["id"], "t1")

    def test_refusal_and_cut_off(self):
        for stop in ("refusal", "max_tokens"):
            self.server.stop = stop
            with self.assertRaises(ModelError):
                Agent(CORPUS, Claude()).ask("?")


if __name__ == "__main__":
    unittest.main()
