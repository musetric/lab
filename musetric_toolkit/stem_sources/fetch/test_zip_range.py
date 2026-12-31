import io
import struct
import unittest
import zipfile

from musetric_toolkit.stem_sources.fetch import zip_range


def two_files() -> tuple[bytes, dict[str, bytes]]:
    kept = {"first.txt": bytes(range(200)), "second.txt": b"two" * 70}
    whole = io.BytesIO()
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in kept.items():
            archive.writestr(name, data)
    return whole.getvalue(), kept


def read_all(data: bytes) -> dict[str, bytes]:
    stream = io.BytesIO(data)
    infos = zipfile.ZipFile(stream).infolist()
    return {
        info.filename: zip_range.read_member(stream, info, at)
        for info, at in zip(infos, zip_range.addresses(infos), strict=False)
    }


class ZipRange(unittest.TestCase):
    def setUp(self) -> None:
        zip_range.WRAP = 1 << 32

    def test_a_whole_zip_is_read(self) -> None:
        data, kept = two_files()
        self.assertEqual(read_all(data), kept)

    def test_addresses_that_start_anew_are_followed(self) -> None:
        data, kept = two_files()
        zip_range.WRAP = wrap = data.index(b"second.txt") - 30
        end = data.rindex(b"PK\x05\x06")
        entries = data.index(b"PK\x01\x02")
        second = data.index(b"PK\x01\x02", entries + 4)
        wrapped = bytearray(data)
        wrapped[second + 42 : second + 46] = struct.pack("<L", 0)
        wrapped[end + 16 : end + 20] = struct.pack("<L", entries - wrap)
        self.assertEqual(read_all(bytes(wrapped)), kept)

    def test_a_broken_zip_is_refused(self) -> None:
        data, _ = two_files()
        broken = bytes(4) + data[4:]
        with self.assertRaises(zipfile.BadZipFile):
            read_all(broken)


if __name__ == "__main__":
    unittest.main()
