import math
import struct
import sys
import wave

RATE = 44100
SECONDS = 1.5
LEVEL = 10 ** (-30 / 20)
FADE_SECONDS = 0.02
TONE_HZ = 880


def ring() -> bytes:
    count = int(RATE * SECONDS)
    fade = int(RATE * FADE_SECONDS)
    frames = bytearray()
    for index in range(count):
        gain = min(1.0, index / fade, (count - 1 - index) / fade)
        sample = LEVEL * gain * math.sin(2 * math.pi * TONE_HZ * index / RATE)
        frames += struct.pack("<h", int(32767 * sample))
    return bytes(frames)


if __name__ == "__main__":
    with wave.open(sys.argv[1], "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(ring())
