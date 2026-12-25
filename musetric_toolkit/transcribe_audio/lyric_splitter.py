UPPERCASE_SPLIT_MIN_LINE_DURATION = 1.2
SOFT_PUNCT_SPLIT_MIN_WORDS = 6
HELD_PUNCT_SPLIT_MIN_WORDS = 4
HELD_PUNCT_REST_MIN_WORDS = 3
HELD_WORD_SECONDS = 0.5
LONGEST_LINE_SECONDS = 8.0
SHORTEST_PART_WORDS = 2


def _starts_with_upper(text: str) -> bool:
    for ch in text:
        if ch.isalpha():
            return ch.isupper()
    return False


def _ends_with_strong_punct(text: str) -> bool:
    return text.endswith((".", "!", "?"))


def _ends_with_soft_punct(text: str) -> bool:
    return text.endswith((",", ";", ":"))


def _join_words(words: list[dict]) -> str:
    return " ".join(word["text"] for word in words if word["text"])


def _normalize_words(words: list[dict]) -> list[dict]:
    return [
        {"text": word["text"].strip(), "start": word["start"], "end": word["end"]}
        for word in words
        if word["text"].strip()
    ]


def _splits_before(word: dict, current: list[dict], line_start: float) -> bool:
    previous = current[-1]
    line_duration = max(0.0, previous["end"] - line_start)
    return (
        _ends_with_strong_punct(previous["text"])
        or (
            _ends_with_soft_punct(previous["text"])
            and len(current) >= SOFT_PUNCT_SPLIT_MIN_WORDS
        )
        or (
            _starts_with_upper(word["text"])
            and not _starts_with_upper(previous["text"])
            and line_duration >= UPPERCASE_SPLIT_MIN_LINE_DURATION
        )
    )


def _split_words_on_capitalization(words: list[dict]) -> list[list[dict]]:
    lines = []
    current: list[dict] = []
    line_start = 0.0
    for word in words:
        if current and not _splits_before(word, current, line_start):
            current.append(word)
            continue
        if current:
            lines.append(current)
        current = [word]
        line_start = word["start"]
    if current:
        lines.append(current)
    return lines


def _split_at_held_punct(line: list[dict]) -> list[list[dict]]:
    for cut in range(
        HELD_PUNCT_SPLIT_MIN_WORDS, len(line) - HELD_PUNCT_REST_MIN_WORDS + 1
    ):
        last = line[cut - 1]
        held = line[cut]["start"] - last["start"]
        if _ends_with_soft_punct(last["text"]) and held >= HELD_WORD_SECONDS:
            return [line[:cut], *_split_at_held_punct(line[cut:])]
    return [line]


def _hold_and_rest(word: dict, following: dict) -> float:
    start = following["start"]
    return start - word["start"] + (start - word["end"])


def _split_long_line(line: list[dict]) -> list[list[dict]]:
    seconds = line[-1]["end"] - line[0]["start"]
    cuts = range(SHORTEST_PART_WORDS, len(line) - SHORTEST_PART_WORDS + 1)
    if not cuts or seconds <= LONGEST_LINE_SECONDS:
        return [line]

    def weight(cut: int) -> float:
        return _hold_and_rest(line[cut - 1], line[cut]) * min(cut, len(line) - cut)

    best = max(cuts, key=weight)
    return [*_split_long_line(line[:best]), *_split_long_line(line[best:])]


def _split_segment(segment: dict) -> list[dict]:
    text = segment["text"].strip()
    if not text:
        return []
    normalized_words = _normalize_words(segment.get("words", []))
    if normalized_words:
        lines = [
            part
            for line in _split_words_on_capitalization(normalized_words)
            for held in _split_at_held_punct(line)
            for part in _split_long_line(held)
        ]
        if len(lines) > 1:
            return [
                {
                    "start": line[0]["start"],
                    "end": line[-1]["end"],
                    "text": _join_words(line),
                    "words": line,
                }
                for line in lines
            ]
    return [
        {
            "start": segment["start"],
            "end": segment["end"],
            "text": text,
            **({"words": normalized_words} if normalized_words else {}),
        }
    ]


def split_segments_by_lyrics(segments: list[dict]) -> list[dict]:
    return [line for segment in segments for line in _split_segment(segment)]
