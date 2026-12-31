import contextlib
import io
import tempfile
import threading
import time
import unittest
import urllib.request
from email.message import Message
from pathlib import Path
from urllib.parse import urlsplit
from urllib.response import addinfourl

from musetric_toolkit.stem_sources.fetch.gate import (
    Closed,
    Gate,
    Site,
    parse,
    target_of,
)

PAUSE = 0.3


class RulesTest(unittest.TestCase):
    def test_the_longest_rule_wins_and_a_tie_allows(self) -> None:
        robots = parse(
            "User-agent: *\nDisallow: /a\nAllow: /a/b\nDisallow: /a/b/*.zip$\nAllow:"
            " /same\nDisallow: /same\nDisallow:\n"
        )
        self.assertEqual(
            [
                robots.allows(target)
                for target in (
                    "/a/c",
                    "/a/b/c",
                    "/a/b/c.zip",
                    "/a/b/c.zip?x",
                    "/same",
                    "/",
                )
            ],
            [False, True, False, True, True, True],
        )

    def test_escapes_and_comments(self) -> None:
        robots = parse(
            "\ufeffUser-Agent: *  # all\r\nDisallow: /%7ename/\r\nDisallow:"
            " /caf\u00e9\r\n"
        )
        self.assertFalse(robots.allows(target_of("https://a.org/~name/b")))
        self.assertFalse(robots.allows(target_of("https://a.org/caf%c3%a9")))

    def test_a_word_against_training_is_read(self) -> None:
        self.assertFalse(
            parse(
                "User-agent: *\nContent-Signal: search=yes, ai-train=no,"
                " use=reference\nAllow: /\n"
            ).training
        )
        self.assertTrue(
            parse(
                "User-agent: *\nContent-Signal: search=yes, ai-train=yes\nAllow: /\n"
            ).training
        )
        self.assertFalse(
            parse(
                "User-agent: *\nDisallow: /admin/\n\nUser-agent: GPTBot\nUser-agent:"
                " ClaudeBot\nDisallow: /\n"
            ).training
        )
        self.assertTrue(
            parse(
                "User-agent: *\nAllow: /\n\nUser-agent: ClaudeBot\nCrawl-delay:"
                " 1\nDisallow: /search\n"
            ).training
        )


class Answers(urllib.request.HTTPHandler):
    def __init__(self, test: "GateTest") -> None:
        super().__init__()
        self.test = test

    def http_open(self, req: urllib.request.Request) -> addinfourl:
        path = urlsplit(req.full_url).path
        self.test.asked.append(path)
        status, text, headers = 200, "content", Message()
        if path == "/robots.txt":
            status, text = self.test.robots
        elif path == "/moved":
            status, text = 302, ""
            headers["Location"] = self.test.moved
        answer = addinfourl(io.BytesIO(text.encode()), headers, req.full_url, status)
        answer.msg = "said"
        return answer


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.asked: list[str] = []
        self.robots = (200, "User-agent: *\nDisallow: /shut\n")
        self.moved = ""
        self.base = "http://127.0.0.1:1"
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        before = urllib.request._opener
        self.addCleanup(urllib.request.install_opener, before)
        urllib.request.install_opener(urllib.request.build_opener(Answers(self)))

    def gate(self, **line) -> Gate:
        site = {
            "site": "here",
            "hosts": ("127.0.0.1",),
            "read": "2026-12-26",
            "terms": (),
            "programs": "allowed",
            "training": "not forbidden",
            "pause": 0.0,
        }
        gate = Gate([Site(**(site | line))], Path(self.folder) / "gate.sqlite")
        gate.opener.add_handler(Answers(self))
        gate.opener.handle_open["http"] = [Answers(self)]
        return gate

    def test_an_open_address_comes_and_the_rules_are_read_once(self) -> None:
        for _ in range(2):
            with self.gate().ask(self.base + "/open") as answer:
                self.assertEqual(answer.read(), b"content")
        self.assertEqual(self.asked, ["/robots.txt", "/open", "/open"])

    def test_a_refusal_ends_a_program_that_catches_every_exception(self) -> None:
        with self.assertRaises(Closed), contextlib.suppress(Exception):
            self.gate().ask(self.base + "/shut/a")
        self.assertEqual(self.asked, ["/robots.txt"])

    def test_no_request_without_terms_that_allow_it(self) -> None:
        for line in (
            {"hosts": ("elsewhere.org",)},
            {"read": None},
            {"programs": "forbidden"},
            {"training": "forbidden"},
            {"closed": "it refused us"},
        ):
            with self.assertRaises(Closed):
                self.gate(**line).ask(self.base + "/open")
        self.assertEqual(self.asked, [])

    def test_a_redirect_goes_through_the_same_door(self) -> None:
        for moved in (
            self.base + "/shut",
            self.base.replace("127.0.0.1", "localhost") + "/open",
        ):
            self.moved = moved
            with self.assertRaises(Closed):
                self.gate().ask(self.base + "/moved")
        self.assertEqual(self.asked, ["/robots.txt", "/moved", "/moved"])

    def test_a_line_may_open_only_some_paths_of_a_host(self) -> None:
        gate = self.gate(paths=("/open/",))
        self.assertEqual(gate.site_of(self.base + "/open/song.wav").site, "here")
        self.assertEqual(self.gate().site_of(self.base).site, "here")
        for path in (
            "",
            "/",
            "/opened",
            "/closed/open/",
            "/open/../closed",
            "/open/%2e%2e/closed",
        ):
            with self.assertRaises(Closed, msg=path):
                gate.site_of(self.base + path)

    def test_rules_that_cannot_be_read_close_the_site(self) -> None:
        for status, error in ((403, Closed), (429, OSError), (503, OSError)):
            self.robots = (status, "")
            with self.assertRaises(error):
                self.gate().ask(self.base + "/open")
        self.assertNotIn("/open", self.asked)
        self.robots = (404, "")
        self.gate().ask(self.base + "/open").close()
        self.assertEqual(self.asked.count("/open"), 1)

    def test_an_empty_answer_does_not_open_what_was_shut(self) -> None:
        gate = self.gate()
        with self.assertRaises(Closed):
            gate.ask(self.base + "/shut")
        with gate.opened() as store:
            store.execute("UPDATE robots SET day = '2026-12-25'")
        self.robots = (200, "")
        with self.assertRaises(Closed):
            gate.ask(self.base + "/shut")
        self.assertEqual(self.asked, ["/robots.txt", "/robots.txt"])

    def test_all_processes_together_keep_the_pause(self) -> None:
        begun = time.time()
        workers = [
            threading.Thread(
                target=lambda: self.gate(pause=PAUSE).ask(self.base + "/open").close()
            )
            for _ in range(3)
        ]
        self.gate(pause=PAUSE).check(self.base + "/open")
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertGreaterEqual(time.time() - begun, 3 * PAUSE)
        self.assertEqual(self.asked.count("/open"), 3)


if __name__ == "__main__":
    unittest.main()
