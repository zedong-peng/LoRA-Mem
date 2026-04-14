#!/usr/bin/env python3
"""
Conversation-to-memory serialization helpers for strict-honest LoRA-Mem runs.

All builders operate on the raw LOCOMO conversation structure and only reorder,
label, or lightly filter source text. They never look at benchmark QA pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


MEMORY_FORMATS = (
    "raw_dialogue",
    "session_memory",
    "fact_memory",
    "salience_memory",
)

MONTH_WORDS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

TIME_WORDS = (
    "today",
    "tomorrow",
    "yesterday",
    "morning",
    "afternoon",
    "evening",
    "night",
    "week",
    "month",
    "year",
)

SALIENT_KEYWORDS = {
    "family": (
        "husband",
        "wife",
        "partner",
        "son",
        "daughter",
        "mom",
        "mother",
        "dad",
        "father",
        "brother",
        "sister",
        "aunt",
        "uncle",
        "cousin",
        "grandma",
        "grandmother",
        "grandpa",
        "grandfather",
        "family",
    ),
    "work": (
        "job",
        "work",
        "office",
        "career",
        "company",
        "manager",
        "coworker",
        "boss",
        "promotion",
        "interview",
        "salary",
        "project",
        "startup",
    ),
    "education": (
        "school",
        "college",
        "university",
        "class",
        "degree",
        "student",
        "teacher",
        "professor",
        "study",
        "studying",
        "graduat",
    ),
    "health": (
        "doctor",
        "hospital",
        "therapy",
        "appointment",
        "medication",
        "injury",
        "anxiety",
        "depression",
        "health",
    ),
    "travel": (
        "trip",
        "travel",
        "flight",
        "hotel",
        "vacation",
        "visit",
        "visited",
        "moving",
        "moved",
        "relocat",
        "tokyo",
        "boston",
        "florida",
        "california",
        "paris",
        "london",
    ),
    "preference": (
        "favorite",
        "love",
        "like",
        "enjoy",
        "prefer",
        "hobby",
        "passion",
        "fan",
        "music",
        "movie",
        "film",
        "game",
        "book",
        "sport",
        "food",
    ),
    "life_event": (
        "married",
        "engaged",
        "divorce",
        "pregnant",
        "baby",
        "adopt",
        "birthday",
        "funeral",
        "wedding",
        "anniversary",
        "moved",
        "lost my job",
        "new job",
        "graduat",
    ),
    "plan": (
        "plan",
        "planning",
        "going to",
        "will",
        "next week",
        "next month",
        "next year",
        "hope to",
        "want to",
    ),
}

GREETING_PATTERNS = (
    "good to see you",
    "how have you been",
    "what's up",
    "how are you",
    "nice to see you",
    "see you later",
)


@dataclass
class MemoryView:
    text: str
    stats: Dict[str, int]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def iter_sessions(conv: Dict) -> Iterable[Tuple[int, str, Sequence[Dict]]]:
    session_keys = [
        key
        for key, value in conv.items()
        if key.startswith("session_") and isinstance(value, list)
    ]
    session_keys.sort(key=lambda key: int(key.split("_")[1]))
    for key in session_keys:
        session_num = int(key.split("_")[1])
        yield session_num, conv.get(f"session_{session_num}_date_time", ""), conv[key]


def split_sentences(text: str) -> List[str]:
    text = normalize_ws(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def classify_sentence(sentence: str) -> List[str]:
    lower = sentence.lower()
    tags: List[str] = []
    if any(month in lower for month in MONTH_WORDS) or any(
        word in lower for word in TIME_WORDS
    ) or re.search(r"\b\d{1,4}\b", lower):
        tags.append("time")
    for tag, keywords in SALIENT_KEYWORDS.items():
        if any(keyword in lower for keyword in keywords):
            tags.append(tag)
    if re.search(r"\b(age|years old|months old|turns? \d+)\b", lower):
        tags.append("attribute")
    if re.search(r"\b(friend|relationship|dating|single)\b", lower):
        tags.append("relationship")
    return sorted(set(tags))


def is_low_information(sentence: str) -> bool:
    lower = sentence.lower().strip(" .!?")
    if len(lower.split()) <= 3:
        return True
    if any(pattern in lower for pattern in GREETING_PATTERNS):
        return True
    if lower in {"hey", "hi", "hello", "thanks", "thank you"}:
        return True
    return False


def is_salient_sentence(sentence: str) -> bool:
    if is_low_information(sentence):
        return False
    tags = classify_sentence(sentence)
    if tags:
        return True
    lower = sentence.lower()
    if re.search(r"\b(my|our|his|her|their)\b", lower) and re.search(
        r"\b(friend|job|family|dog|cat|house|apartment|book|trip|project)\b", lower
    ):
        return True
    return False


def _render_raw_dialogue(
    conv: Dict, include_dia_id: bool, include_session_headers: bool
) -> MemoryView:
    lines: List[str] = []
    turns = 0
    for session_num, date_str, session_turns in iter_sessions(conv):
        if include_session_headers:
            if date_str:
                lines.append(f"[Session {session_num} - {date_str}]")
            else:
                lines.append(f"[Session {session_num}]")
        for turn in session_turns:
            turns += 1
            speaker = turn.get("speaker", "Speaker")
            text = normalize_ws(turn.get("text", ""))
            dia_id = turn.get("dia_id", "")
            if include_dia_id and dia_id:
                lines.append(f"{dia_id} {speaker}: {text}")
            else:
                lines.append(f"{speaker}: {text}")
    text = "\n".join(lines)
    return MemoryView(
        text=text,
        stats={
            "sessions": sum(1 for _ in iter_sessions(conv)),
            "turns": turns,
            "sentences": sum(len(split_sentences(turn.get("text", ""))) for _, _, turns_ in iter_sessions(conv) for turn in turns_),
            "kept_sentences": sum(len(split_sentences(turn.get("text", ""))) for _, _, turns_ in iter_sessions(conv) for turn in turns_),
            "lines": len(lines),
        },
    )


def _render_session_memory(conv: Dict) -> MemoryView:
    lines = [
        "Conversation Memory",
        f"Participants: {conv.get('speaker_a', 'Speaker A')} | {conv.get('speaker_b', 'Speaker B')}",
    ]
    turn_count = 0
    sentence_count = 0
    for session_num, date_str, session_turns in iter_sessions(conv):
        header = f"[Session {session_num}]"
        if date_str:
            header += f" {date_str}"
        lines.append(header)
        for turn in session_turns:
            turn_count += 1
            sentences = split_sentences(turn.get("text", ""))
            sentence_count += len(sentences)
            speaker = turn.get("speaker", "Speaker")
            dia_id = turn.get("dia_id", "")
            text = normalize_ws(turn.get("text", ""))
            lines.append(f"- {dia_id or '?'} | {speaker} | {text}")
    return MemoryView(
        text="\n".join(lines),
        stats={
            "sessions": sum(1 for _ in iter_sessions(conv)),
            "turns": turn_count,
            "sentences": sentence_count,
            "kept_sentences": sentence_count,
            "lines": len(lines),
        },
    )


def _render_fact_memory(conv: Dict, salient_only: bool) -> MemoryView:
    lines = [
        "Fact Memory",
        f"Participants: {conv.get('speaker_a', 'Speaker A')} | {conv.get('speaker_b', 'Speaker B')}",
    ]
    turn_count = 0
    sentence_count = 0
    kept_sentences = 0
    for session_num, date_str, session_turns in iter_sessions(conv):
        lines.append(f"[S{session_num}] {date_str}" if date_str else f"[S{session_num}]")
        for turn in session_turns:
            turn_count += 1
            speaker = turn.get("speaker", "Speaker")
            for sentence in split_sentences(turn.get("text", "")):
                sentence_count += 1
                if salient_only and not is_salient_sentence(sentence):
                    continue
                kept_sentences += 1
                tags = classify_sentence(sentence)
                meta_parts = [speaker]
                if tags:
                    meta_parts.append(",".join(tags))
                lines.append(
                    f"- [{' | '.join(meta_parts)}] {sentence}"
                )
    return MemoryView(
        text="\n".join(lines),
        stats={
            "sessions": sum(1 for _ in iter_sessions(conv)),
            "turns": turn_count,
            "sentences": sentence_count,
            "kept_sentences": kept_sentences,
            "lines": len(lines),
        },
    )


def build_memory_view(
    conv: Dict,
    memory_format: str = "raw_dialogue",
    include_dia_id: bool = False,
    include_session_headers: bool = True,
) -> MemoryView:
    if memory_format not in MEMORY_FORMATS:
        raise ValueError(
            f"Unsupported memory_format={memory_format!r}. "
            f"Expected one of {', '.join(MEMORY_FORMATS)}."
        )
    if memory_format == "raw_dialogue":
        return _render_raw_dialogue(conv, include_dia_id, include_session_headers)
    if memory_format == "session_memory":
        return _render_session_memory(conv)
    if memory_format == "fact_memory":
        return _render_fact_memory(conv, salient_only=False)
    return _render_fact_memory(conv, salient_only=True)
