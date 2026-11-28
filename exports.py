import io
from collections import defaultdict
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from analysis import digest, synth_input

COLUMNS = [
    "rq_id",
    "code",
    "theme",
    "finding",
    "evidence_id",
    "quote",
    "passage",
    "transcript_id",
    "paragraph",
    "timestamp",
    "state",
    "lga",
    "ward",
    "method",
    "group",
    "status",
]


def workbook(framework, records, notes):
    wb = Workbook()
    wb.remove(wb.active)
    questions = {r["rq_id"]: r["question"] for r in framework}

    def sheet(name, headers, rows, preamble=()):
        ws = wb.create_sheet(name)
        for row in [*preamble, headers, *rows]:
            ws.append(list(row))
            for cell in ws[ws.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        header_row = len(preamble) + 1
        for c in ws[header_row]:
            c.fill = PatternFill("solid", fgColor="174F53")
            c.font = Font(color="FFFFFF", bold=True)
        ws.freeze_panes = f"A{header_row + 1}"
        ws.auto_filter.ref = (
            f"A{header_row}:{get_column_letter(len(headers))}{ws.max_row}"
        )
        if preamble:
            for i, row in enumerate(preamble, 1):
                if len(row) > 1:
                    ws.merge_cells(
                        start_row=i,
                        start_column=2,
                        end_row=i,
                        end_column=min(7, len(headers)),
                    )
                    ws.row_dimensions[i].height = 40
        for i, col in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(i)].width = (
                64
                if col in ("Quote", "Passage", "Finding", "Question", "Statement")
                else 23
            )
        return ws

    sheet(
        "Read Me",
        ["Item", "Description"],
        [
            (
                "Scope",
                "Approved findings from the visible project scope. An evidence ID identifies a quote within a source passage. Counts are not numbers of people.",
            ),
            (
                "Location",
                "Paragraph numbers count Word body paragraphs or TXT lines. Timestamp is the source time block. Quotes are from the reviewed de-identified text.",
            ),
            (
                "Synthesis",
                "Saved manager-reviewed statements appear in Synthesis. Each cites evidence IDs. Updated evidence requires synthesis review.",
            ),
            (
                "No rows",
                "A question without approved evidence remains in the workbook.",
            ),
        ],
    )
    sheet(
        "RQ Overview",
        ["RQ ID", "Question", "Distinct excerpts", "Transcripts"],
        [
            (
                rq,
                title,
                len({r["evidence_id"] for r in records if r["rq_id"] == rq}),
                len({r["transcript_id"] for r in records if r["rq_id"] == rq}),
            )
            for rq, title in questions.items()
        ],
    )
    synth = []
    for rq in questions:
        note = notes.get(rq, {})
        if note and note["digest"] == digest(synth_input(records, rq)):
            synth.extend(
                (rq, c["statement"], ", ".join(c["evidence_ids"]))
                for c in note["claims"]
            )
    sheet("Synthesis", ["RQ ID", "Statement", "Evidence IDs"], synth)
    groups = defaultdict(list)
    for r in records:
        groups[(r["rq_id"], r["group"], r["code"], r["finding"])].append(
            r["evidence_id"]
        )
    sheet(
        "Findings Matrix",
        ["RQ ID", "Respondent group", "Code", "Finding", "Evidence IDs"],
        [(*k, ", ".join(dict.fromkeys(v))) for k, v in groups.items()],
    )
    headers = [k.replace("_", " ").title() for k in COLUMNS]
    for rq in questions:
        summaries = [
            ("Reviewed synthesis", text + " [" + ids + "]")
            for rid, text, ids in synth
            if rid == rq
        ]
        preamble = [
            ("Question", questions[rq]),
            *(
                summaries
                or [
                    (
                        "Synthesis",
                        "No current manager-reviewed synthesis in this export.",
                    )
                ]
            ),
        ]
        ws = sheet(
            rq,
            headers,
            [[r[k] for k in COLUMNS] for r in records if r["rq_id"] == rq],
            preamble,
        )
        ws.sheet_properties.pageSetUpPr.fitToPage = True
    refs = defaultdict(list)
    for r in records:
        refs[r["evidence_id"]].append(r)
    shared = [
        "evidence_id",
        "quote",
        "passage",
        "transcript_id",
        "paragraph",
        "timestamp",
        "state",
        "lga",
        "ward",
        "group",
    ]
    sheet(
        "All Evidence",
        [k.replace("_", " ").title() for k in shared] + ["RQ and code links"],
        [
            [items[0][k] for k in shared]
            + [", ".join(dict.fromkeys(r["rq_id"] + " / " + r["code"] for r in items))]
            for items in refs.values()
        ],
    )
    sheet(
        "Code Coverage",
        ["RQ ID", "Code", "Description", "Distinct excerpts"],
        [
            (
                f["rq_id"],
                f["code"],
                f["description"],
                len(
                    {
                        r["evidence_id"]
                        for r in records
                        if r["rq_id"] == f["rq_id"] and r["code"] == f["code"]
                    }
                ),
            )
            for f in framework
        ],
    )
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
