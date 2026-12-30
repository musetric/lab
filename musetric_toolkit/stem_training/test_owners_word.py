from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from musetric_toolkit.stem_training.review import (
    GOOD,
    LOOKED_AT,
    NOT_HEARD,
    ONLY_TESTS,
    SYNTHESISED,
    fault_of,
    sha_of_text,
    word_of,
)

ASKED = {
    "kind": "choice",
    "options": ["clean", "noise between the lines", "a hum below", "something else"],
}
META = {
    "options": {
        "voice": ["all is well", "noise is left"],
        "tone": ["all is well", "too dull"],
    },
    "part_kinds": {
        "voice": {
            "question": "What do you hear in the cleaned tracks?",
            "options": "voice",
        },
        "raw": {},
    },
    "items": [
        {
            "id": "horn",
            "parts": [],
            "questions": [
                {
                    "id": "horn.clean",
                    "text": "Is the recording clean?",
                    "parts": [ASKED, {"kind": "text"}],
                }
            ],
        },
        {
            "id": "bass",
            "parts": [],
            "questions": [
                {
                    "id": "bass.clean",
                    "text": "Is the recording clean?",
                    "parts": [ASKED],
                }
            ],
        },
        {
            "id": "song",
            "parts": [
                {"file": "lead", "kind": "voice"},
                {"file": "raw", "kind": "raw"},
            ],
            "questions": [
                {
                    "id": "song.fine",
                    "text": "Is it clean?",
                    "parts": [{"kind": "choice", "options": ["clean", "not clean"]}],
                },
                {
                    "id": "song.hiss",
                    "text": "Do you hear hiss?",
                    "parts": [{"kind": "choice", "options": ["no", "yes"]}],
                },
            ],
        },
    ],
}
SAID = {
    "horn.clean.0": "clean",
    "setsong.lead.0": "all is well",
    "song.fine.0": "clean",
    "song.hiss.0": "no",
    "bass.clean.0": "clean + something else",
    "bass.clean.1": "very quiet, it does not matter",
}


class ReviewEvidence(unittest.TestCase):

    def setUp(self):
        self.held = tempfile.TemporaryDirectory()
        self.rounds, self.data = (
            Path(self.held.name) / "rounds",
            Path(self.held.name) / "data",
        )
        for folder, name, what in (
            (self.rounds, "listen-meta.json", META),
            (self.data, "answers.json", {"answers": SAID}),
        ):
            (folder / "round-1").mkdir(parents=True)
            (folder / "round-1" / name).write_text(json.dumps(what), encoding="utf-8")

    def tearDown(self):
        self.held.cleanup()

    def fault(
        self,
        question: str = "horn.clean",
        answer: str = "clean",
        teaches: bool = True,
        sounds: tuple[str, ...] = ("a",),
        **more,
    ) -> str:
        row = {
            "song": "x",
            "heard": [
                {
                    "sound": "a",
                    "page": "round-1",
                    "question": question,
                    "answer": answer,
                    **more,
                }
            ],
        }
        return fault_of(row, list(sounds), teaches, self.rounds, self.data)

    def test_an_answer_saved_on_the_page_lets_a_row_in(self):
        self.assertEqual(self.fault(), "")
        self.assertEqual(self.fault("setsong.lead", "all is well"), "")

    def test_a_sentence_is_no_proof(self):
        self.assertIn(
            "no page",
            fault_of(
                {"accepted": "called clean by the reviewer by ear"},
                ["a"],
                True,
                self.rounds,
                self.data,
            ),
        )
        self.assertIn("no question", self.fault(""))
        self.assertIn("no such page", self.fault(page="round-2"))
        self.assertIn("nothing of this name", self.fault("oboe.clean"))

    def test_the_answer_there_has_to_be_the_one_the_row_names(self):
        self.assertIn(
            "the answer there is clean + something else", self.fault("bass.clean")
        )
        self.assertIn(
            "answered clean + something else",
            self.fault("bass.clean", "clean + something else"),
        )
        (self.data / "round-1" / "answers.json").write_text(
            json.dumps({"answers": {"horn.clean.0": ""}}), encoding="utf-8"
        )
        self.assertIn("the answer there is none", self.fault())

    def test_the_question_has_to_be_about_noise(self):
        self.assertIn("did not ask about noise", self.fault("song.fine"))
        self.assertIn("nobody has said which answer", self.fault("song.hiss", "no"))

    def test_what_was_changed_after_the_owner_heard_it_waits(self):
        self.assertIn("not heard it as it is now", self.fault(sounds=("b",)))
        self.assertIn("not heard it as it is now", self.fault(sounds=("a", "b")))

    def test_words_beside_the_answer_have_to_be_read(self):
        said = {**SAID, "horn.clean.1": "a hum is heard"}
        (self.data / "round-1" / "answers.json").write_text(
            json.dumps({"answers": said}), encoding="utf-8"
        )
        self.assertIn("nobody has read", self.fault())
        self.assertEqual(self.fault(beside_sha256=sha_of_text("a hum is heard")), "")

    def test_a_noise_the_owner_called_insignificant_may_test_and_not_teach(self):
        given = {
            "question": "bass.clean",
            "answer": "clean + something else",
            "for": ONLY_TESTS,
            "beside_sha256": sha_of_text(SAID["bass.clean.1"]),
        }
        self.assertEqual(self.fault(teaches=False, **given), "")
        self.assertIn("only test", self.fault(**given))
        self.assertIn(
            "nobody has read",
            self.fault(teaches=False, **{**given, "beside_sha256": "another"}),
        )
        self.assertIn("answered", self.fault(teaches=False, **{**given, "for": None}))

    def test_a_synthesiser_has_a_word_of_its_own_that_leads_back_to_the_rule(self):
        rule = {
            "question": "horn.clean.1",
            "answer": SYNTHESISED,
            "beside_sha256": sha_of_text("a synthesiser has no noise"),
            "shown_by": "its partials",
        }
        self.assertIn("does not stand there", self.fault(**rule))
        (self.data / "round-1" / "answers.json").write_text(
            json.dumps({"answers": {"horn.clean.1": "a synthesiser has no noise"}}),
            encoding="utf-8",
        )
        self.assertEqual(self.fault(**rule), "")
        self.assertIn(
            "what shows that it is a synthesiser",
            self.fault(**{**rule, "shown_by": ""}),
        )
        self.assertEqual(word_of({"heard": [{"page": "round-1", **rule}]}), SYNTHESISED)


class AnAcceptedVersion(unittest.TestCase):
    both = tuple(
        {"sound": "a", "commit": "aaa", "by": by, "verdict": GOOD}
        for by in ("coordinator", "critic")
    )

    def setUp(self):
        self.held = tempfile.TemporaryDirectory()
        self.data, self.accepted = (
            Path(self.held.name),
            Path(self.held.name) / "accepted.json",
        )
        self.answered(
            {"one.now.0": "better than last time", "two.now.0": "better than last time"}
        )
        self.version = {
            "commit": "aaa",
            "page": "round-1",
            "pieces": ["one.now", "two.now"],
            "answer": "better than last time",
        }
        self.looked(*self.both)

    def tearDown(self):
        self.held.cleanup()

    def answered(self, answers: dict) -> None:
        (self.data / "round-1").mkdir(exist_ok=True)
        (self.data / "round-1" / "answers.json").write_text(
            json.dumps({"answers": answers}), encoding="utf-8"
        )

    def looked(self, *looks: dict) -> None:
        (self.data / LOOKED_AT).parent.mkdir(parents=True, exist_ok=True)
        (self.data / LOOKED_AT).write_text(
            "".join(json.dumps(look) + "\n" for look in looks), encoding="utf-8"
        )

    def fault(self, commit: str = "aaa", **more) -> str:
        self.accepted.write_text(
            json.dumps({"versions": [{**self.version, **more}]}), encoding="utf-8"
        )
        return fault_of(
            {"cut_by": commit}, ["a"], True, data=self.data, accepted=self.accepted
        )

    def test_a_cut_by_the_accepted_version_teaches_once_both_have_looked_at_it(self):
        self.assertEqual(self.fault(), "")
        self.looked()
        self.assertIn("the coordinator has not looked at it", self.fault())
        self.looked(self.both[0])
        self.assertIn("the critic has not looked at it", self.fault())
        self.looked(*self.both, {**self.both[1], "verdict": "a breath is gone"})
        self.assertIn("the critic looked at it: a breath is gone", self.fault())

    def test_a_cut_by_an_accepted_version_is_never_told_as_called_clean(self):
        self.fault(answered="2026-12-30")
        self.assertEqual(
            word_of({"cut_by": "aaa"}, self.accepted),
            (
                "cut by a version the reviewer accepted (round-1, "
                "2026-12-30), looked at by the coordinator and the "
                "critic"
            ),
        )
        self.assertEqual(word_of({"cut_by": "bbb"}, self.accepted), "")
        self.assertEqual(
            word_of(
                {
                    "cut_by": "aaa",
                    "heard": [
                        {"page": "round-1", "question": "horn.clean", "answer": "clean"}
                    ],
                },
                self.accepted,
            ),
            "the reviewer, round-1, horn.clean: clean",
        )

    def test_a_version_the_owner_has_not_heard_says_so_and_needs_both_looks(self):
        self.version = {"commit": "aaa", NOT_HEARD: "the coordinator's word"}
        self.assertEqual(
            self.fault("aaaff"),
            "the coordinator looked at a cut by aaa, this one is by aaaff",
        )
        self.assertEqual(self.fault(), "")
        self.assertEqual(
            word_of({"cut_by": "aaa"}, self.accepted),
            (
                "cut by version aaa, looked at by the coordinator and "
                "the critic, not heard by the reviewer"
            ),
        )
        self.looked(self.both[1])
        self.assertIn("the coordinator has not looked at it", self.fault())
        self.assertIn("a version that is not accepted", self.fault("aa"))

    def test_another_version_waits_until_it_is_named(self):
        self.assertIn("a version that is not accepted", self.fault("bbb"))
        self.assertIn("a version that is not accepted", self.fault(""))
        self.looked(*({**look, "commit": "bbb"} for look in self.both))
        self.assertIn("looked at a cut by bbb, this one is by aaa", self.fault())

    def test_the_answers_are_looked_up_on_their_page(self):
        self.answered(
            {
                "one.now.0": "better than last time",
                "two.now.0": "better than last time + noise is heard",
            }
        )
        self.assertIn("two.now not answered better than last time", self.fault())
        self.answered(
            {
                "one.now.0": "better than last time",
                "two.now.0": "better than last time",
                "two.now.1": "a squeak at 0:27",
            }
        )
        self.assertIn("beside two.now that nobody has read", self.fault())
        self.assertEqual(
            self.fault(beside_sha256={"two.now": sha_of_text("a squeak at 0:27")}), ""
        )
        self.assertIn("not answered", self.fault(pieces=[]))
        self.assertIn("not answered", self.fault(page="round-2"))


if __name__ == "__main__":
    unittest.main()
