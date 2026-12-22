"""Локальный корпус учебных материалов: каталог и поиск по фрагментам.

Аргументы поиска не содержат путей: читаются только файлы `*.md` из настроенной папки.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

MAX_FRAGMENT = 700
MAX_FILE_BYTES = 100_000
STEM = 6
STOP_WORDS = frozenset(
    "и в во на по о об от до из за для что это как какие какой какая к ко с со у не ли мне мой "
    "объясни объяснение найди расскажи составь кратко краткое материал материалам материалах "
    "материалы учебным учебных конспект конспекте документам относятся относится такое".split()
)


class MaterialsError(Exception):
    """Корпус недоступен или повреждён."""


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    summary: str
    fragments: tuple[str, ...]


def _parse(text: str) -> Document:
    match = re.match(r"---\n(.*?)\n---\n(.*)", text.replace("\r\n", "\n"), re.S)
    if not match:
        raise MaterialsError("Материалы сейчас недоступны.")
    meta = dict(line.split(": ", 1) for line in match[1].splitlines() if ": " in line)
    fragments = tuple(
        part.strip()[:MAX_FRAGMENT] for part in re.split(r"\n(?=## )", match[2]) if part.strip()
    )
    return Document(meta["id"], meta["title"], meta.get("summary", ""), fragments)


def load_documents(folder: Path) -> list[Document]:
    try:
        root = folder.resolve(strict=True)
        documents = []
        for path in sorted(root.glob("*.md")):
            real = path.resolve(strict=True)
            if real.parent != root or real.stat().st_size > MAX_FILE_BYTES:
                continue  # ссылка наружу или слишком большой файл
            documents.append(_parse(real.read_text(encoding="utf-8")))
    except (OSError, KeyError, ValueError) as exc:
        raise MaterialsError("Материалы сейчас недоступны.") from exc
    if len({item.document_id for item in documents}) != len(documents):
        raise MaterialsError("Материалы сейчас недоступны.")
    return documents


def _stems(text: str) -> list[str]:
    words = re.findall(r"[a-zа-я0-9]+", text.casefold().replace("ё", "е"))
    return [word[:STEM] for word in words if word not in STOP_WORDS and len(word) > 1]


def catalog(folder: Path) -> list[dict[str, str]]:
    return [
        {"document_id": item.document_id, "title": item.title, "summary": item.summary}
        for item in load_documents(folder)
    ]


def search(folder: Path, query: str, limit: int) -> list[dict[str, str]]:
    """Фрагменты с совпавшими основами слов; редкие слова весят больше (IDF)."""
    wanted = set(_stems(query))
    pieces = [
        (item, part, _stems(part), set(_stems(item.title)))
        for item in load_documents(folder)
        for part in item.fragments
    ]
    weight = {
        stem: math.log(1 + len(pieces) / max(1, sum(stem in words for _, _, words, _ in pieces)))
        for stem in wanted
    }
    scored = []
    for item, part, words, title in pieces:
        found = wanted & set(words)
        if not found and not wanted & title:
            continue
        score = sum(weight[stem] * (1 + math.log(max(1, words.count(stem)))) for stem in found)
        score += sum(weight[stem] for stem in wanted & title)
        scored.append((score, item, part))
    scored.sort(key=lambda row: -row[0])
    return [
        {"document_id": item.document_id, "title": item.title, "fragment": part}
        for _, item, part in scored[:limit]
    ]
