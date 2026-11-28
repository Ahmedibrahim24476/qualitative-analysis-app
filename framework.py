"""Import the study's Word framework or a reusable question-to-code CSV."""

import csv
import io
import re
from docx import Document

FIELDS = ["rq_id", "question", "code", "description", "theme"]


def validate(rows):
    if not rows:
        raise ValueError("Include at least one mapping.")
    questions, codes, pairs = {}, {}, {}
    reserved = {"synthesis", "overview"}
    for raw in rows:
        row = {key: (raw.get(key) or "").strip() for key in FIELDS}
        if not all(row.values()):
            raise ValueError("Every mapping needs " + ", ".join(FIELDS))
        rq, code = row["rq_id"], row["code"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,23}", rq):
            raise ValueError("Use a short question ID starting with a letter.")
        if rq.casefold() in reserved or any(
            q != rq and q.casefold() == rq.casefold() for q in questions
        ):
            raise ValueError("Choose a distinct question ID suitable for an Excel tab.")
        if rq in questions and questions[rq] != row["question"]:
            raise ValueError(f"Conflicting question text for {rq}.")
        if code in codes and codes[code] != row["description"]:
            raise ValueError(f"Conflicting descriptions for {code}.")
        if (rq, code) in pairs and pairs[rq, code] != row:
            raise ValueError(f"Conflicting mappings for {rq} and {code}.")
        questions[rq], codes[code], pairs[rq, code] = (
            row["question"],
            row["description"],
            row,
        )
    return list(pairs.values())


def read_framework(name, data):
    if name.lower().endswith(".csv"):
        return validate(list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")))))
    doc = Document(io.BytesIO(data))
    definitions, children = {}, {}
    theme = parent = ""
    for p in doc.paragraphs:
        line = p.text.strip()
        heading = re.match(r"\d+\.\s*(.*?)\s*\(Node:", line)
        if heading:
            theme, parent = heading[1], ""
        entry = re.match(r"^([A-Z][A-Z0-9_]+)(?:\s*\([^)]*\))?\s*:\s*(.+)", line)
        if entry:
            code, desc = entry.groups()
            definitions[code] = (desc, theme)
            if code.startswith("SUB_") and parent:
                children.setdefault(parent, []).append(code)
            else:
                parent = code
    table = next(
        (
            t
            for t in doc.tables
            if len(t.columns) >= 4
            and "research question" in t.rows[0].cells[1].text.lower()
        ),
        None,
    )
    if table is None:
        raise ValueError(
            "Use a mapped CSV or a Word framework with the supplied study layout."
        )
    rows = []
    for i, row in enumerate(table.rows[1:], 1):
        question = row.cells[1].text.strip()
        for code in re.findall(r"\b[A-Z][A-Z0-9_]+\b", row.cells[3].text):
            for key in [code, *children.get(code, [])]:
                if key not in definitions:
                    raise ValueError(f"Missing description for {key}.")
                desc, theme = definitions[key]
                rows.append(
                    dict(
                        rq_id=f"RQ{i}",
                        question=question,
                        code=key,
                        description=desc,
                        theme=theme,
                    )
                )
    return validate(rows)


def csv_bytes(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")
