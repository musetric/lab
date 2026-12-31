import unittest
from pathlib import Path

from musetric_toolkit.multitracks.processed import arguments, chosen


def row(source: str | None, key: str | None, edits: dict | None = None) -> dict:
    return dict(
        id="t1",
        joint_assessment=dict(trial_id=key, trial_source=source),
        noise_replays=[dict(trial_id="first"), dict(trial_id="second")],
        raw_rebuild=dict(
            trial_id="raw",
            archive_name="takes.zip",
            source_page="page",
            layers_after_manual=edits,
        ),
    )


class TestProcessed(unittest.TestCase):
    def test_the_chosen_cut_names_its_own_way(self) -> None:
        archive = Path("takes.zip")
        self.assertEqual(arguments(row("noise_replays", "second"), None), ["second"])
        self.assertEqual(
            arguments(row("raw_rebuild", "raw"), archive), ["t1", "takes.zip"]
        )
        self.assertEqual(
            arguments(row("raw_rebuild", "raw", {"cleaned": {}}), archive),
            ["t1", "takes.zip", "--apply-edits"],
        )

    def test_a_cut_that_cannot_be_found_is_refused(self) -> None:
        for bad in (
            row("noise_replays", "third"),
            row("raw_rebuild", "first"),
            row(None, None),
            dict(row(None, None), joint_assessment=None),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                chosen(bad)
        with self.assertRaisesRegex(ValueError, "--archive takes.zip"):
            arguments(row("raw_rebuild", "raw"), None)


if __name__ == "__main__":
    unittest.main()
