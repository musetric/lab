from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"

BASE = {
    "answers.js": "base/answers.js",
    "by-eye.js": "base/by-eye.js",
    "dom.js": "base/dom.js",
    "growing.js": "base/growing.js",
    "index.html": "base/index.html",
    "items.js": "base/items.js",
    "kept.js": "base/kept.js",
    "layers-index.js": "base/layers-index.js",
    "layers.js": "base/layers.js",
    "listen.css": "base/listen.css",
    "listen.js": "base/listen.js",
    "loop.js": "base/loop.js",
    "loudness.js": "base/loudness.js",
    "player.js": "base/player.js",
    "questions.js": "base/questions.js",
    "quiet.js": "base/quiet.js",
    "round.js": "base/round.js",
    "spectrogram.js": "base/spectrogram.js",
    "summary.js": "base/summary.js",
    "tabs.js": "base/tabs.js",
    "ticks.js": "base/ticks.js",
    "time.js": "base/time.js",
    "timeline.js": "base/timeline.js",
    "together.js": "base/together.js",
    "view.js": "base/view.js",
    "warning.js": "base/warning.js",
}

PLACES = BASE | {
    "questions.js": "questions/alone.js",
    "questions-plain.js": "base/questions.js",
}
MARKS = PLACES | {
    "questions.js": "questions/marks.js",
    "questions-alone.js": "questions/alone.js",
}

QUEUE = BASE | {
    "questions-alone.js": "questions/alone.js",
    "questions-marks.js": "questions/marks.js",
    "questions-plain.js": "base/questions.js",
    "questions.js": "questions/queue.js",
}

WORDS = QUEUE | {
    "listen-plain.css": "base/listen.css",
    "listen-plain.js": "base/listen.js",
    "listen.css": "words/listen.css",
    "listen.js": "words/listen.js",
    "player-plain.js": "base/player.js",
    "player.js": "words/player.js",
    "tabs-plain.js": "base/tabs.js",
    "tabs.js": "words/tabs.js",
    "words.js": "words/words.js",
}

LAYERS = WORDS | {
    "items-before.js": "base/items.js",
    "items.js": "layers/items.js",
    "listen-before.css": "words/listen.css",
    "listen.css": "layers/listen.css",
    "player-before.js": "words/player.js",
    "player.js": "layers/player.js",
}

VERSIONS = BASE | {
    "index.html": "versions/index.html",
    "versions.css": "versions/versions.css",
    "versions.js": "versions/versions.js",
}

SHEET = BASE | {
    "index.html": "sheet/index.html",
    "sheet.css": "sheet/sheet.css",
    "sheet.js": "sheet/sheet.js",
}

BANDS = SHEET | {
    "bands.css": "bands/bands.css",
    "bands.js": "bands/bands.js",
    "index.html": "bands/index.html",
}

SONGS = BASE | {
    "items-plain.js": "base/items.js",
    "items.js": "songs/items.js",
    "listen-before.css": "words/listen.css",
    "listen-layers.css": "songs/listen-layers.css",
    "listen-plain.css": "base/listen.css",
    "listen-plain.js": "base/listen.js",
    "listen.css": "songs/listen.css",
    "listen.js": "words/listen.js",
    "player-plain.js": "base/player.js",
    "player.js": "songs/player.js",
    "words.js": "words/words.js",
}

PASSAGES = SONGS | {
    "items-songs.js": "songs/items.js",
    "items.js": "passages/items.js",
    "listen-songs.css": "songs/listen.css",
    "listen.css": "passages/listen.css",
    "loudness.js": "passages/loudness.js",
    "player-songs.js": "songs/player.js",
    "player.js": "passages/player.js",
}

HARMONICS = PASSAGES | {
    "items.js": "harmonics/items.js",
    "kept-plain.js": "base/kept.js",
    "kept.js": "harmonics/kept.js",
    "listen-passages.css": "passages/listen.css",
    "listen.css": "harmonics/listen.css",
    "player.js": "harmonics/player.js",
    "spectrogram-plain.js": "base/spectrogram.js",
    "spectrogram.js": "harmonics/spectrogram.js",
}

INSTRUMENTS = PASSAGES | {
    "heard-with.js": "instruments/heard-with.js",
    "items.js": "instruments/items.js",
    "listen-passages.css": "passages/listen.css",
    "listen.css": "instruments/listen.css",
    "spectrogram-plain.js": "base/spectrogram.js",
    "spectrogram.js": "harmonics/spectrogram.js",
}

COMPARISON = SONGS | {
    "heard-with.js": "instruments/heard-with.js",
    "items-before.js": "base/items.js",
    "items-layers.js": "layers/items.js",
    "items.js": "comparison/items.js",
    "listen-layers.css": "layers/listen.css",
    "listen.css": "comparison/listen.css",
    "loudness.js": "passages/loudness.js",
    "player-before.js": "words/player.js",
    "player-layers.js": "layers/player.js",
    "player.js": "comparison/player.js",
    "said-last-time.css": "comparison/said-last-time.css",
    "said-last-time.js": "comparison/said-last-time.js",
    "side.js": "comparison/side.js",
    "spectrogram-plain.js": "base/spectrogram.js",
    "spectrogram.js": "comparison/spectrogram.js",
    "time-plain.js": "base/time.js",
    "time.js": "comparison/time.js",
}

TAKES = INSTRUMENTS | {
    "items-before.js": "base/items.js",
    "items-layers.js": "layers/items.js",
    "items-take.js": "instruments/items.js",
    "items.js": "takes/items.js",
    "listen-take.css": "instruments/listen.css",
    "listen.css": "takes/listen.css",
    "player-before.js": "words/player.js",
    "player-layers.js": "layers/player.js",
    "player-take.js": "passages/player.js",
    "player.js": "takes/player.js",
    "said-last-time.css": "comparison/said-last-time.css",
    "said-last-time.js": "comparison/said-last-time.js",
}

REVIEW = COMPARISON | {"spectrogram-plain.js": "review/spectrogram-plain.js"}

BUILDER = REVIEW | {
    "listen.js": "base/listen.js",
    "listen-review.css": REVIEW["listen.css"],
    "listen.css": "builder/listen.css",
    "tabs-plain.js": BASE["tabs.js"],
    "tabs-review.js": WORDS["tabs.js"],
    "tabs.js": "builder/tabs.js",
    "questions-plain.js": BASE["questions.js"],
    "questions.js": "builder/questions.js",
    "events.js": "builder/events.js",
    "comment-fields.js": "builder/comment-fields.js",
    "comments.js": "builder/comments.js",
    "context.js": "builder/context.js",
    "items-review.js": REVIEW["items.js"],
    "items.js": "builder/items.js",
    "player-review.js": REVIEW["player.js"],
    "player.js": "builder/player.js",
}

PAGES = {
    "builder": BUILDER,
    "base": BASE,
    "single": BASE
    | {
        "index.html": "single/index.html",
        "one-at-a-time.js": "single/one-at-a-time.js",
    },
    "places": PLACES,
    "marks": MARKS,
    "queue": QUEUE,
    "words": WORDS,
    "layers": LAYERS,
    "versions": VERSIONS,
    "sheet": SHEET,
    "bands": BANDS,
    "songs": SONGS,
    "passages": PASSAGES,
    "harmonics": HARMONICS,
    "instruments": INSTRUMENTS,
    "comparison": COMPARISON,
    "takes": TAKES,
    "review": REVIEW,
}
