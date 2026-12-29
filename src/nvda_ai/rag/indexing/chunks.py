"""Section-aware recursive splitting using the encoder's untruncated tokenizer."""

import json
import re
from dataclasses import asdict, dataclass

from .documents import collection, digest

BOUNDARIES = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+")
HEADING = re.compile(r"^(?:#{1,6}\s+|item\s+\d{1,2}[a-z]?[.: ]|part\s+[IVX]+\b)", re.IGNORECASE)
PAGE = re.compile(r"^\[Page (\d+)\]$")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def sections(text):
    page = 0
    heading = "Document"
    block = []
    table = False
    lines = text.splitlines()
    for index, line in enumerate(lines):
        clean = line.strip()
        marker = PAGE.fullmatch(clean)
        title = HEADING.match(clean) and len(clean) < 180
        is_table = " | " in clean and (
            table or (index + 1 < len(lines) and " | " in lines[index + 1])
        )
        if marker or title or (clean and table != is_table):
            if block and any(block):
                yield page, heading, table, "\n".join(block).strip()
            block = []
        if marker:
            page = int(marker[1])
            continue
        if title:
            heading = clean.lstrip("# ")
            # The heading travels as metadata on every passage in this section.
            continue
        if clean:
            table = is_table
        block.append(clean)
    if any(block):
        yield page, heading, table, "\n".join(block).strip()


def split(text, tokenizer, limit, overlap):
    """Prefer paragraphs, then lines and sentences. Split long runs at token offsets."""

    def ids(value):
        return tokenizer.encode(value, add_special_tokens=False)

    def units(value, depth=0):
        value = value.strip()
        if not value:
            return
        tokens = ids(value)
        if len(tokens.ids) <= limit:
            yield value
        elif depth < len(BOUNDARIES):
            for sub in re.split(BOUNDARIES[depth], value):
                yield from units(sub, depth + 1)
        else:
            while len(tokens.ids) > limit:
                end = tokens.offsets[limit - 1][1]
                if not end:
                    raise ValueError("Invalid tokenizer boundary")
                yield value[:end]
                value = value[end:].lstrip()
                tokens = ids(value)
            if value:
                yield value

    current = ""
    for part in units(text):
        candidate = (current + "\n" + part).strip()
        if current and len(ids(candidate).ids) > limit:
            yield current
            suffix = ids(current).offsets[-overlap:] if overlap else []
            current = part
            if suffix:
                tail = candidate[suffix[0][0] :]
                if len(ids(tail).ids) <= limit:
                    current = tail
        else:
            current = candidate
    if current:
        yield current


def chunks(doc, mode, tokenizer, model, limit=220, overlap=32):
    if not 0 <= overlap < limit <= 254:
        raise ValueError("MiniLM requires overlap < chunk size <= 254")
    meta = asdict(doc)
    meta.pop("text")
    key = digest(json.dumps(meta, sort_keys=True).encode())
    meta.update(
        document_id=key,
        collection=collection(doc.ticker),
        synthetic=mode == "demo",
        corpus=mode,
        embedding_model=model,
        edition_day=int(doc.edition.replace("-", "")),
    )
    position = 0
    for page, title, table, body in sections(doc.text):
        header = body.splitlines()[0] if table else ""
        header_tokens = len(tokenizer.encode(header, add_special_tokens=False).ids)
        repeat = table and len(body.splitlines()) > 1 and header_tokens < limit // 2
        if repeat:
            body = body.split("\n", 1)[1]
        for piece in split(
            body, tokenizer, limit - header_tokens if repeat else limit, 0 if table else overlap
        ):
            text = header + "\n" + piece if repeat else piece
            size = len(tokenizer.encode(text).ids)
            if size > limit + 2:
                raise ValueError("Chunk would be truncated by the embedding model")
            content = digest(text.encode())
            details = dict(
                meta,
                page=page,
                section=title,
                ordinal=position,
                table=table,
                tokens=size,
                content_hash=content,
            )
            yield Chunk(digest(json.dumps(details, sort_keys=True).encode()), text, details)
            position += 1
    if not position:
        raise ValueError(f"No indexable text in {doc.ticker}")
