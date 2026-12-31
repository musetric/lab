import json
import tempfile
import unittest
from pathlib import Path

from musetric_toolkit.denoise_audio.audio_io import digest
from musetric_toolkit.multitracks.project import project
from musetric_toolkit.multitracks.project_cuts import (
    Cut,
    chosen,
    cut_voices,
    pointed,
)
from musetric_toolkit.multitracks.project_tables import TABLES, Dataset

ROLES = {"lead": "a", "backing": "b", "instrumental": "c"}
SONGS = {
    "taught": ("Ann", "Dan"),
    "kept": ("Bea", "Fay"),
    "waits": ("Cat", "Dan"),
    "mixed": ("Ann", "Dan"),
}


class MadeUpDataset(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "dataset"
        self.output = Path(tmp.name) / "project"
        self.rows: dict[str, list[dict]] = {name: [] for name in TABLES}
        for song, (singer, player) in SONGS.items():
            gain = -4.0 if song == "mixed" else None
            self.rows["music"].append(dict(id=song, gain_db=gain))
            for role in ROLES:
                self.track(song, role, player if role == "instrumental" else singer)
        (backing,) = (row for row in self.rows["tracks"] if row["id"] == "taught-b")
        self.rows["computed_stems"].append(
            dict(
                id="taught-b",
                sha256=backing["sha256"],
                operations=["fixed_filter"],
                unexplained_db=-5.0,
                summary="an equalizer",
            )
        )
        self.side("kept", "testing", separation=True)
        self.side("waits", "undecided")
        self.event("mixed", "instrumental", ["lead_vocal_in_accompaniment"])
        self.rows["events"][-1]["restrictions"] = ["exclude_clean_reference"]
        self.event("taught", "lead", ["breath"], evidence=["reviewed_exclusion"])
        self.rows["events"][-1]["recipe_rules"] = [
            dict(layer="clean", binding="any_recipe", recipe_sha256=None),
            dict(layer="noise", binding="cleaned_sha256", recipe_sha256="cut"),
        ]
        self.event("taught", "lead", ["noise"], evidence=["blind_pause_review"])
        self.decide("taught", "training", "skip_interval", start_s=61.5, end_s=70)
        self.decide("kept", "evaluation", "reserve_singer")
        self.rows["noise_intervals"].append(
            dict(
                id="n1",
                recording="taught",
                track="taught-c",
                file_id="taught-c",
                sha256="",
                kind="never_noise",
                start_s=1.0,
                end_s=2.0,
                usage=None,
                gain_db=None,
                reason="a street",
                training_exclusion=None,
            )
        )

    def steady(self, song: str, usage: str) -> None:
        key = f"{song}-a"
        self.rows["noise_intervals"].append(
            dict(
                self.rows["noise_intervals"][0],
                id=f"steady {key}",
                recording=song,
                track=key,
                file_id=key,
                kind="steady_noise",
                usage=usage,
                label="hiss",
                level_db=-70.0,
                mono=True,
                sample_rate=44100,
                top_hz=None,
                mains_hz=None,
                lines_hz=None,
            )
        )

    def track(self, song: str, role: str, person: str) -> None:
        key = f"{song}-{ROLES[role]}"
        audio = self.root / "aligned" / "audio" / f"{key}.flac"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_text(key, encoding="utf-8")
        named = dict(recording=song, role=role, sha256=digest(audio))
        self.rows["tracks"].append(dict(id=key, path=f"audio/{key}.flac", **named))
        self.rows["files"].append(
            dict(
                id=key,
                recording_ids=[song],
                kind="aligned",
                path=f"aligned/audio/{key}.flac",
                sha256=named["sha256"],
                artist=person,
                is_alternate=False,
                review_only=False,
                incomplete=False,
            )
        )
        self.rows["usage"].append(
            dict(
                experiment="noise_network",
                track=key,
                side="learning",
                basis="contributors",
                reason="a reason",
                contributors=[person],
            )
        )
        pages = {row["name"]: row for row in self.rows["author_pages"]}
        if person not in pages:
            pages[person] = dict(
                id=person,
                name=person,
                also=[],
                state="read",
                read_on="2026-12-31",
                pages=[f"https://example.org/{person}"],
                note=None,
                tracks=[],
            )
            self.rows["author_pages"].append(pages[person])
        pages[person]["tracks"].append(key)
        self.rows["processing"].append(
            dict(
                id=key,
                recording=song,
                role=role,
                leakage=None,
                manual_review=None,
                joint_assessment=None,
                noise_replays=[],
            )
        )
        self.rows["rooms"].append(
            dict(
                id=key,
                sha256=named["sha256"],
                room_db={"1000": -80.0},
                under_db={"1000": 40.0},
            )
        )
        shifts = [dict(start_s=0, shifts_s=[8])]
        self.rows["repeats"].append(
            dict(id=key, shift_allowed=True, reason="", places=shifts, **named)
        )

    def side(self, song: str, side: str, *, separation: bool = False) -> None:
        for row in [row for row in self.rows["usage"] if song in row["track"]]:
            row["side"] = side
            if separation:
                self.rows["usage"].append(dict(row, experiment="stem_separation"))

    def event(
        self, song: str, role: str, labels: list[str], evidence: list[str] | None = None
    ) -> None:
        self.rows["events"].append(
            dict(
                id=f"e{len(self.rows['events'])}",
                recording=song,
                track=f"{song}-{ROLES[role]}",
                target="aligned",
                labels=labels,
                evidence_types=evidence or [],
                restrictions=[],
                recipe_rules=[],
                start_s=3.0,
                end_s=4.0,
                summary="the singer is heard in it",
            )
        )

    def decide(self, song: str, purpose: str, decision: str, **place: float) -> None:
        self.rows["decisions"].append(
            dict(
                recording=song,
                track=None,
                applies_to=purpose,
                decision=decision,
                action="",
                reason="a decision",
                **place,
            )
        )

    def write(self) -> None:
        for name, rows in self.rows.items():
            path = self.root / TABLES[name][0]
            path.parent.mkdir(parents=True, exist_ok=True)
            lines = "".join(json.dumps(row) + "\n" for row in rows)
            path.write_text(lines, encoding="utf-8")


class ProjectTests(MadeUpDataset):
    def made(self) -> None:
        self.write()
        project(self.root, self.output)

    def read(self, name: str) -> list | dict:
        return json.loads((self.output / "tools" / name).read_text(encoding="utf-8"))

    def test_only_what_may_teach_is_listed(self) -> None:
        self.made()
        songs = {song["song"]: song for song in self.read("train/songs.json")}
        self.assertEqual(set(songs), {"taught", "mixed"})
        self.assertEqual(set(songs["mixed"]["stems"]), {"dry_lead", "backing"})
        self.assertEqual(songs["taught"]["skip"], [["1:01.50", "1:10.00"]])
        for song in songs.values():
            for stem in song["stems"].values():
                path = self.output / "audio" / stem["file"]
                self.assertEqual(digest(path), stem["sha256"])
        why = {row["track"]: row["why"] for row in self.read("train/not_learned.json")}
        self.assertEqual(len(why), 7)
        self.assertTrue(why["kept-a"].startswith("testing"))
        self.assertTrue(why["waits-c"].startswith("undecided"))
        self.assertIn("heard in it", why["mixed-c"])

    def test_what_only_tests_is_guarded(self) -> None:
        self.made()
        kept = {
            row["sha256"] for row in self.rows["tracks"] if row["recording"] == "kept"
        }
        guard = {row["sha256"] for row in self.read("train/second_guard.json")}
        self.assertEqual(guard, kept)
        reserved = self.read("train/outlook.json")["recordings"]
        self.assertEqual({row["song"] for row in reserved}, {"kept"})
        self.assertIn("Bea", {row.get("singer") for row in reserved})
        sides = self.read("train/noise_sides.json")
        self.assertEqual(
            sides["sides"],
            {
                "Ann": "learning",
                "Bea": "testing",
                "Dan": "learning",
                "Fay": "testing",
            },
        )
        self.assertIn("waits dry_lead", sides["recordings that stay out"])

    def test_one_reserved_part_reserves_its_recording(self) -> None:
        rows = [row for row in self.rows["usage"] if row["track"] == "taught-b"]
        self.rows["usage"].append(
            dict(rows[0], experiment="stem_separation", side="testing")
        )
        self.made()
        songs = self.read("train/songs.json")
        self.assertEqual([song["song"] for song in songs], ["mixed"])
        self.assertEqual(self.read("train/guest_bands.json"), {"without-its-voice": []})
        guard = {row["song"] for row in self.read("train/second_guard.json")}
        self.assertEqual(guard, {"kept", "taught"})

    def test_places_keep_their_rules(self) -> None:
        self.made()
        place = {"voice": "taught.dry_lead", "from": 3.0, "to": 4.0}
        reason = {"reason": "the singer is heard in it"}
        self.assertEqual(
            self.read("train/held_seconds.json"),
            [
                {**place, **reason, "forbids": "clean sound"},
                {**place, **reason, "forbids": "noise", "of": "cut"},
            ],
        )
        (street,) = self.read("train/never_noise.json")
        self.assertEqual(street["pieces"], [[1.0, 2.0]])
        (named,) = self.read("eyes/pause_names.json")["pieces"]
        self.assertEqual((named["track"], named["kind"]), ("dry_lead", "noise"))

    def test_a_measured_doubt_holds_and_the_rest_stays(self) -> None:
        self.event("mixed", "lead", ["bleed"], evidence=["headphone_bound"])
        self.rows["events"][-1]["recipe_rules"] = [
            dict(layer="clean", binding="any_recipe", recipe_sha256=None)
        ]
        self.decide("mixed", "clean_voice", "keep_rest")
        self.rows["decisions"][-1]["track"] = "mixed-a"
        self.made()
        held = {row["voice"] for row in self.read("train/held_seconds.json")}
        self.assertEqual(held, {"taught.dry_lead", "mixed.dry_lead"})
        self.assertEqual(
            self.read("train/held_seconds.settings.json"),
            {"over the quarter": {"mixed.dry_lead": "stays"}},
        )

    def test_rooms_and_gains_follow_their_recordings(self) -> None:
        self.made()
        truth = self.output / "audio" / "first-training" / "critique" / "truth"
        teach, others = (
            {
                row["voice"].split(".")[0]
                for row in json.loads(path.read_text())["voices"]
            }
            for path in (truth / "own-noise.json", truth / "testing" / "own-noise.json")
        )
        self.assertEqual((teach, others), ({"taught", "mixed"}, {"kept", "waits"}))
        songs = {song["song"]: song for song in self.read("train/songs.json")}
        self.assertEqual(songs["mixed"]["gain_db"], -4.0)
        self.assertNotIn("gain_db", songs["taught"])
        self.rows["rooms"][0]["sha256"] = "another"
        self.write()
        with self.assertRaisesRegex(ValueError, "rooms.jsonl is about another file"):
            project(self.root, self.output.with_name("again"))

    def test_a_known_person_in_a_test_is_named(self) -> None:
        with self.assertNoLogs(level="WARNING"):
            self.made()
        row = next(row for row in self.rows["usage"] if row["track"] == "kept-a")
        row.update(side="neither", contributors=["Ann"])
        self.write()
        again = self.output.with_name("again")
        with self.assertLogs(level="WARNING") as told:
            project(self.root, again)
        self.assertIn("recordings of Ann", told.output[0])
        self.assertEqual(
            json.loads((again / "project.json").read_text())[
                "people on both sides of stem_separation"
            ],
            {"Ann": {"teaches in": ["mixed", "taught"], "is tested in": ["kept"]}},
        )

    def test_a_noise_stands_where_its_performers_stand(self) -> None:
        self.steady("taught", "learning")
        self.steady("kept", "held_out")
        self.steady("mixed", "held_out")
        (row,) = (row for row in self.rows["usage"] if row["track"] == "mixed-a")
        row["side"] = "neither"
        self.steady("waits", "learning")
        self.made()
        noises = self.read("rounds/steady_noises.json")
        halves = {row["noise"]: row["half"] for row in noises["pieces"]}
        self.assertEqual(
            halves, {"taught.dry_lead": "learning", "kept.dry_lead": "testing"}
        )
        why = {row["noise"]: row["why"] for row in noises["left_out"]}
        self.assertEqual(set(why), {"mixed.dry_lead", "waits.dry_lead"})
        self.assertIn("performers undecided", why["waits.dry_lead"])
        self.assertIn("performers learning", why["mixed.dry_lead"])

    def test_the_settings_follow_the_sides(self) -> None:
        self.made()
        self.assertEqual(
            self.read("rounds/steady_noises.settings.json"),
            {"halves_by_hand": self.read("train/noise_sides.json")["sides"]},
        )
        self.assertEqual(
            self.read("eyes/pause_noise.settings.json"),
            {
                "band_holds_the_singer": ["mixed"],
                "cleaner_tests": ["kept", "waits"],
            },
        )

    def test_a_computed_stem_carries_its_mark(self) -> None:
        self.made()
        (mark,) = self.read("train/computed_stems.json")
        songs = {song["song"]: song for song in self.read("train/songs.json")}
        self.assertEqual((mark["song"], mark["stem"]), ("taught", "backing"))
        self.assertEqual(mark["sha256"], songs["taught"]["stems"]["backing"]["sha256"])
        self.rows["computed_stems"][0]["sha256"] = "another"
        self.write()
        with self.assertRaisesRegex(ValueError, "another file than taught-b"):
            project(self.root, self.output.with_name("again"))

    def test_a_reserved_recording_that_teaches_is_refused(self) -> None:
        self.decide("taught", "evaluation", "reserve_recording")
        with self.assertRaisesRegex(ValueError, "lets it teach"):
            self.made()

    def test_the_authors_say_whether_their_pages_were_read(self) -> None:
        (cat,) = (row for row in self.rows["author_pages"] if row["name"] == "Cat")
        cat.update(state="not_read", read_on=None, pages=[], also=["Cat Two"])
        for row in self.rows["usage"]:
            if row["track"] == "waits-c":
                row["contributors"] = ["somebody of Cat and Dan"]
                cat["tracks"].append("waits-c")
        self.made()
        rows = {row["author"]: row for row in self.read("fetch/authors.json")}
        self.assertEqual(rows["Ann"]["state"], "read and nothing found")
        self.assertEqual(rows["Cat"]["state"], "held")
        self.assertEqual(rows["Cat"]["also"], ["Cat Two"])
        both = rows["somebody of Cat and Dan"]
        self.assertEqual(both["state"], "held")
        self.assertEqual(both["pages"], ["https://example.org/Dan"])

    def test_an_unread_author_does_not_teach(self) -> None:
        self.rows["author_pages"][0].update(state="not_read")
        with self.assertRaisesRegex(ValueError, "lets taught-a teach.*pages of Ann"):
            self.made()

    def test_an_unknown_author_is_refused(self) -> None:
        self.rows["author_pages"].pop(0)
        with self.assertRaisesRegex(ValueError, "who stands for Ann"):
            self.made()

    def test_a_person_on_both_sides_is_refused(self) -> None:
        (row,) = (row for row in self.rows["usage"] if row["track"] == "mixed-a")
        row.update(side="testing", contributors=["Ann", "Eve"])
        with self.assertRaisesRegex(
            ValueError, "Ann teaches in taught dry_lead.* and tests in mixed dry_lead$"
        ):
            self.made()
        self.assertFalse(self.output.exists())

    def test_an_unknown_decision_is_refused(self) -> None:
        self.decide("taught", "training", "something_new")
        with self.assertRaisesRegex(ValueError, "something_new"):
            self.made()

    def test_a_gap_in_the_dataset_stops_it(self) -> None:
        self.write()
        usage, audio = (
            self.root / "metadata" / "usage.jsonl",
            self.root / "aligned" / "audio" / "taught-a.flac",
        )
        whole = usage.read_text(encoding="utf-8")
        for broken, says in (
            (None, "no table metadata/usage.jsonl"),
            (whole.replace('"side"', '"half"'), "no field side"),
            ("\n".join(whole.splitlines()[1:]), "gives no side to taught-a"),
        ):
            with self.subTest(says=says):
                usage.unlink()
                if broken:
                    usage.write_text(broken, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, says):
                    project(self.root, self.output)
                usage.write_text(whole, encoding="utf-8")
        audio.rename(audio.with_suffix(".away"))
        with self.assertRaisesRegex(ValueError, "taught-a.flac"):
            project(self.root, self.output)
        self.assertFalse(self.output.exists())
        audio.write_text("another sound", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not the file"):
            project(self.root, self.output)


class CutTests(MadeUpDataset):
    def assess(self, key: str, counted: bool, checked: str = "") -> None:
        (row,) = (row for row in self.rows["processing"] if row["id"] == key)
        row["joint_assessment"] = dict(counted=counted, trial_id="first")
        row["noise_replays"] = [
            dict(trial_id=name, layers=dict(cleaned=dict(sha256=f"{name} sound")))
            for name in ("first", "second")
        ]
        row["manual_review"] = dict(
            technical_checks=[
                dict(
                    technical_status="both_checks_passed" if checked else "pending",
                    layer="clean",
                    binding="cleaned_sha256",
                    recipe_sha256=checked,
                )
            ]
        )

    def test_a_cut_is_taken_only_with_a_word_and_a_side(self) -> None:
        self.assess("taught-a", counted=True)
        self.assess("taught-b", counted=False)
        self.assess("mixed-a", counted=False, checked="second sound")
        self.assess("waits-a", counted=True)
        self.write()
        cuts = {cut.voice: cut for cut in chosen(Dataset(self.root))}
        self.assertEqual(set(cuts), {"taught.dry_lead", "mixed.dry_lead"})
        self.assertEqual(cuts["mixed.dry_lead"].run["trial_id"], "second")
        self.assertTrue(cuts["mixed.dry_lead"].looked_at)
        self.assertFalse(cuts["taught.dry_lead"].looked_at)

    def test_a_cut_whose_replay_strays_is_refused(self) -> None:
        self.assess("taught-a", counted=True, checked="first sound")
        (row,) = (row for row in self.rows["processing"] if row["id"] == "taught-a")
        for steps, strays in ((None, False), (256, False), (257, True)):
            row["noise_replays"][0]["render_checks"] = [
                dict(cleaned=dict(max=most)) for most in ((0, steps) if steps else ())
            ]
            self.write()
            (cut,) = chosen(Dataset(self.root))
            self.assertEqual((cut.measured, cut.strays), (steps, strays))
        project(self.root, self.output)
        with self.assertLogs(level="WARNING") as told:
            self.assertEqual(cut_voices(self.root, self.output), [])
        self.assertIn("taught.dry_lead, first: refused", told.output[0])
        accepted = self.output / "tools" / "train" / "accepted_cuts.json"
        self.assertEqual(
            json.loads(accepted.read_text(encoding="utf-8")), {"versions": []}
        )

    def test_a_held_place_follows_the_new_file_of_its_cut(self) -> None:
        run = dict(layers=dict(cleaned=dict(sha256="archived")))
        cut = Cut("t", "taught", "dry_lead", run, "", looked_at=True)
        held = [dict(of="archived"), dict(of="another"), {}]
        once = pointed(held, [(cut, dict(sha256="new"))])
        again = pointed(once, [(cut, dict(sha256="newer"))])
        self.assertEqual([row.get("of") for row in once], ["new", "another", None])
        self.assertEqual([row.get("of") for row in again], ["newer", "another", None])


if __name__ == "__main__":
    unittest.main()
