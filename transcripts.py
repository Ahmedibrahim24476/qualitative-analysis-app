import hashlib
import io
import re
from pathlib import Path
from docx import Document

SPEAKER = re.compile(
    r"(?<!\S)(I|R\s*\d*|interviewer|moderator|respondent\s*\d*|participant\s*\d*):\s*",
    re.I,
)
TIME = re.compile(r"^\s*\[(\d{1,2}:\d{2}:\d{2}[^\]]*)\]\s*")
PII = [
    re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"),
    re.compile(r"(?<!\d)(?:\+?234|0)[\d\s().-]{9,15}\d(?!\d)"),
    re.compile(
        r"\b(?:my name is|my name's|I am called|I am named|I'm the person of)\s+[^,.!?;\n]+",
        re.I,
    ),
]


def propose_name(name):
    stem = re.sub(
        r"(?:[.](?:docx|txt|aac|m4a|mp3)|[._ ])+$", "", Path(name).name, flags=re.I
    )
    if "__" in stem:
        parts = [s.replace("_", " ").strip() for s in stem.split("__")]
        if len(parts) in (4, 5):
            state, lga, *rest = parts
            return [state, lga, rest[0] if len(rest) == 3 else "", *rest[-2:]]
    before, method, group = (
        re.split(r"\b(KII|FGD|IDI)\b", stem.replace("_", " "), maxsplit=1, flags=re.I)
        if re.search(r"\b(KII|FGD|IDI)\b", stem.replace("_", " "), re.I)
        else ("", "", "")
    )
    place = before.strip().split(maxsplit=1)
    group = re.sub(r"^(?:WITH\s+)|\s+Transcript$", "", group.strip(), flags=re.I)
    if len(place) == 2:
        group = re.sub(r"^" + re.escape(place[1]) + r"\s+", "", group, flags=re.I)
    return [
        place[0] if place else "",
        place[1] if len(place) > 1 else "",
        "",
        method.upper(),
        group.strip(),
    ]


def passages(name, data):
    if name.lower().endswith(".docx"):
        lines = [p.text for p in Document(io.BytesIO(data)).paragraphs]
    else:
        lines = data.decode("utf-8-sig").splitlines()
    speaker, time, rows = "Unknown", "", []
    for para, line in enumerate(lines, 1):
        line = line.strip()
        stamp = TIME.match(line)
        if stamp:
            time = stamp[1]
            line = line[stamp.end() :]
        matches = list(SPEAKER.finditer(line))
        starts = [(0, speaker)] + [(m.end(), m[1].strip()) for m in matches]
        ends = [m.start() for m in matches] + [len(line)]
        for (start, label), end in zip(starts, ends):
            value = line[start:end].strip()
            speaker = label
            if not value:
                continue
            clean = value
            for pattern in PII:
                clean = pattern.sub("[redacted]", clean)
            role = (
                "Interviewer"
                if label.lower() in ("i", "interviewer", "moderator")
                else ("Unknown" if label == "Unknown" else "Respondent")
            )
            rows.append(
                dict(
                    id=f"P{para}.{len(rows) + 1}",
                    paragraph=para,
                    time=time,
                    role=role,
                    original=value,
                    text=clean,
                )
            )
    return rows


def approved_passages(source, edited):
    if len(source) != len(edited):
        raise ValueError("The edited table must preserve source rows.")
    cleaned = []
    for original, row in zip(source, edited):
        value = str(row.get("text") or "").strip()
        if not value:
            continue
        # All non-masked characters must be a contiguous source excerpt,
        # with gaps allowed only where the analyst explicitly inserted a mask.
        cursor = 0
        for part in value.split("[redacted]"):
            pos = original["original"].find(part, cursor)
            if pos < 0:
                break
            cursor = pos + len(part)
        if pos < 0:
            raise ValueError(
                f"{original['id']}: copy the original wording or replace identifiers with [redacted]."
            )
        if row["role"] not in ("Interviewer", "Respondent", "Unknown"):
            raise ValueError("Choose a valid speaker role.")
        cleaned.append(
            {
                **{k: original[k] for k in ["id", "paragraph", "time"]},
                "role": row["role"],
                "text": value,
            }
        )
    if not any(p["role"] == "Respondent" for p in cleaned):
        raise ValueError("Identify at least one respondent passage.")
    return cleaned


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()
