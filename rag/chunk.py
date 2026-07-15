"""Load a folder of documents into citable chunks.

Each paragraph becomes one chunk carrying its source filename and a stable id
(e.g. ``expense_policy#2``) so every retrieved fact can be cited back to a
specific place in a specific document.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    id: str          # "<source>#<index>"
    source: str      # filename without extension
    title: str       # document title (first heading)
    text: str

    def citation(self) -> str:
        return f"[{self.id}]"


def load_corpus(corpus_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(glob.glob(os.path.join(corpus_dir, "*.md")) +
                       glob.glob(os.path.join(corpus_dir, "*.txt"))):
        source = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            raw = f.read()

        title = source
        lines = raw.splitlines()
        if lines and lines[0].lstrip().startswith("#"):
            title = lines[0].lstrip("#").strip()

        body = "\n".join(l for l in lines if not l.lstrip().startswith("#"))
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        # Sentence-level chunks: one fact per chunk gives denser matches and
        # more precise citations than whole paragraphs.
        i = 0
        for para in paragraphs:
            flat = " ".join(para.split())
            for sent in _SENT.split(flat):
                sent = sent.strip()
                if sent:
                    chunks.append(Chunk(id=f"{source}#{i}", source=source,
                                        title=title, text=sent))
                    i += 1
    return chunks
