import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from musetric_toolkit.stem_sources.clean.check_noise_floor import beds_from
from musetric_toolkit.stem_sources.clean.noise_laid import PureNoises
from musetric_toolkit.stem_training import never_noise

REST = {
    "song": "one",
    "track": "lead",
    "file": "stems/one/lead.flac",
    "from": 0.3,
    "to": 4.2,
    "half": "testing",
}
HELD = {
    "song": "one",
    "track": "lead",
    "file": "stems/one/lead.flac",
    "pieces": [[3.0, 5.0]],
    "why": "the band in a rest",
}


@patch.object(never_noise, "listed", lambda: [HELD])
class BandInRests(unittest.TestCase):
    def test_a_rest_in_which_the_band_was_found_never_teaches_noise(self) -> None:
        with self.assertRaisesRegex(SystemExit, "never teaches noise"):
            PureNoises([REST], Path())

    def test_nor_does_it_test_the_cut(self) -> None:
        with tempfile.TemporaryDirectory() as held:
            noises = Path(held) / "pure.json"
            noises.write_text(json.dumps([REST]), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "never teaches noise"):
                beds_from(noises, False)


if __name__ == "__main__":
    unittest.main()
