"""Small BM25 retriever over the Markdown knowledge base (no external dependencies).

Text is lowercased and stripped of accents so "preço" matches "preco". The knowledge
base is split at each `# Heading`, so one chunk answers one kind of question.
"""
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "kb"
STOPWORDS = set("a o as os um uma de do da dos das em no na nos nas por para com e ou que se qual quais como quanto quanta quantos voces voce tem tenho posso pode ao ate sao".split())


# customer wording -> the word the knowledge base uses
SYNONYMS = {"horas": "horario", "hora": "horario", "abrem": "horario", "abre": "horario", "abrir": "horario",
            "fecham": "horario", "fecha": "horario", "aberto": "horario", "funcionamento": "horario",
            "cobram": "preco", "custa": "preco", "valor": "preco", "valores": "preco", "quanto": "preco",
            "frete": "entrega", "entregam": "entrega", "entregar": "entrega", "pagar": "pagamento",
            "cartao": "pagamento", "pix": "pagamento", "devolver": "troca", "trocar": "troca", "trocas": "troca",
            "agendo": "agendamento", "agendar": "agendamento", "marcar": "agendamento", "marco": "agendamento",
            "cachorro": "cao", "caes": "cao", "cachorros": "cao", "gato": "gatos"}


def _stem(w: str) -> str:
    w = SYNONYMS.get(w, w)
    for suf in ("mente", "coes", "oes", "am", "em", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 4 and w[-1] in "aeo" else w


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS]


@dataclass
class Chunk:
    title: str
    text: str


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        for block in re.split(r"^# ", path.read_text(encoding="utf-8"), flags=re.M):
            if block.strip():
                title, _, body = block.partition("\n")
                chunks.append(Chunk(title.strip(), body.strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        # the title is repeated so a heading match outweighs a passing mention in the body
        self.docs = [normalize(c.title) * 2 + normalize(c.text) for c in chunks]
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df: dict[str, int] = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 2) -> list[tuple[Chunk, float]]:
        q = normalize(query)
        scored = []
        for chunk, doc in zip(self.chunks, self.docs):
            score = 0.0
            for t in q:
                f = doc.count(t)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
            scored.append((chunk, score))
        return sorted((s for s in scored if s[1] > 0), key=lambda s: -s[1])[:k]
