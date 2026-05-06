from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAINING_DIR = Path("training_data/location_remote_india")
CHUNK_PREFIX = "chunk_"
CHUNK_EXT = ".jsonl"
MAX_LINES_PER_CHUNK = 5000

BASE_TRAIN_X = [
    "remote india",
    "work from home india",
    "anywhere in india remote",
    "india only remote role",
    "remote - india",
    "india (remote)",
    "bangalore india remote",
    "pune india remote",
    "new delhi india remote",
    "hybrid mumbai india",
    "onsite bangalore india",
    "new york usa remote",
    "remote europe",
    "remote worldwide",
    "onsite london uk",
    "hybrid singapore",
]
BASE_TRAIN_Y = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def _chunk_paths() -> list[Path]:
    if not TRAINING_DIR.exists():
        return []
    return sorted(TRAINING_DIR.glob(f"{CHUNK_PREFIX}*{CHUNK_EXT}"))


def _chunk_index(path: Path) -> int:
    name = path.stem
    raw = name.replace(CHUNK_PREFIX, "", 1)
    return int(raw) if raw.isdigit() else 0


def _next_chunk_path() -> Path:
    chunks = _chunk_paths()
    if not chunks:
        return TRAINING_DIR / f"{CHUNK_PREFIX}0001{CHUNK_EXT}"
    next_idx = _chunk_index(chunks[-1]) + 1
    return TRAINING_DIR / f"{CHUNK_PREFIX}{next_idx:04d}{CHUNK_EXT}"


def _latest_writable_chunk() -> Path:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    chunks = _chunk_paths()
    if not chunks:
        return TRAINING_DIR / f"{CHUNK_PREFIX}0001{CHUNK_EXT}"
    last = chunks[-1]
    line_count = 0
    try:
        with last.open("r", encoding="utf-8") as f:
            for _ in f:
                line_count += 1
    except OSError:
        return _next_chunk_path()
    if line_count >= MAX_LINES_PER_CHUNK:
        return _next_chunk_path()
    return last


def _load_persisted_training_data() -> tuple[list[str], list[int]]:
    train_x: list[str] = []
    train_y: list[int] = []
    for path in _chunk_paths():
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    item = json.loads(raw)
                    text = str(item.get("text", "")).strip()
                    label = int(item.get("label", 0))
                    if text and label in (0, 1):
                        train_x.append(text.lower())
                        train_y.append(label)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return train_x, train_y


def append_remote_india_training_example(location_text: str, is_remote_india: bool) -> None:
    text = (location_text or "").strip()
    if not text:
        return
    target = _latest_writable_chunk()
    payload = {"text": text, "label": 1 if is_remote_india else 0}
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    _train_remote_india_model.cache_clear()


def get_remote_india_training_stats() -> dict[str, int]:
    persisted_x, persisted_y = _load_persisted_training_data()
    return {
        "base_examples": len(BASE_TRAIN_X),
        "persisted_examples": len(persisted_x),
        "persisted_positive": sum(1 for y in persisted_y if y == 1),
        "persisted_negative": sum(1 for y in persisted_y if y == 0),
        "chunk_files": len(_chunk_paths()),
    }


@lru_cache(maxsize=1)
def _train_remote_india_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    persisted_x, persisted_y = _load_persisted_training_data()
    train_x = [s.lower() for s in BASE_TRAIN_X] + persisted_x
    train_y = BASE_TRAIN_Y + persisted_y

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    x = vectorizer.fit_transform(train_x)

    model = LogisticRegression(max_iter=300, random_state=42)
    model.fit(x, train_y)
    return vectorizer, model


def is_remote_india_location(location_text: str, threshold: float = 0.55) -> bool:
    if not location_text or not location_text.strip():
        return False

    vectorizer, model = _train_remote_india_model()
    x = vectorizer.transform([location_text.strip().lower()])
    prob_remote_india = float(model.predict_proba(x)[0][1])
    return prob_remote_india >= threshold
