import base64
from html import escape
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import APIConnectionError, APITimeoutError, OpenAI, OpenAIError

from analysis import (
    analyze,
    check_findings,
    digest,
    evidence,
    latest,
    synth_input,
    synthesize,
    validate_claims,
)
from exports import workbook
from framework import csv_bytes, read_framework, validate
from storage import Store
from transcripts import approved_passages, fingerprint, passages, propose_name

ROOT = Path(__file__).parent
st.set_page_config(
    page_title="Fieldwork · Qualitative analysis", page_icon="📖", layout="wide"
)


def private_download(label, data, name, mime):
    # Embed bytes in the authorized session so copying a server media URL cannot
    # grant access to a different user's export.
    encoded = base64.b64encode(data).decode("ascii")
    st.iframe(
        "<style>body{margin:0;font:15px system-ui}a{display:inline-block;background:#176959;"
        "color:white;padding:10px 16px;border-radius:6px;text-decoration:none}</style>"
        f'<a download="{escape(name)}" href="data:{escape(mime)};base64,{encoded}">{escape(label)}</a>',
        height=48,
    )


def seed():
    return read_framework("hpv.csv", (ROOT / "hpv_framework.csv").read_bytes())


def client():
    key = st.secrets.get("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("Configure OPENAI_API_KEY on the server to enable analysis.")
    return OpenAI(api_key=key, timeout=120, max_retries=1)


def openai_error_message(error):
    # API error bodies may include input or credentials. Use fixed messages only.
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if code in ("insufficient_quota", "billing_hard_limit_reached", "billing_not_active"):
        return "OpenAI API quota or billing limit reached. Ask the app owner to check the API organization's billing and limits."
    if code == "model_not_found":
        return "OpenAI model unavailable. Ask the app owner to check OPENAI_MODEL and the API project's model access."
    if code == "context_length_exceeded":
        return "OpenAI input limit exceeded. Ask the app owner to check the input size and model context limit."
    if isinstance(error, APITimeoutError):
        return "The OpenAI request timed out. Retry once. If it recurs, tell the app owner."
    if isinstance(error, APIConnectionError):
        return "Streamlit could not connect to OpenAI. Ask the app owner to check service availability and retry."
    messages = {
        400: "OpenAI rejected the analysis request (400). Ask the app owner to check the model and structured-output settings.",
        401: "OpenAI rejected the API credentials (401). Ask the app owner to check OPENAI_API_KEY in Streamlit Secrets.",
        403: "OpenAI denied access (403). Ask the app owner to check project permissions and model access.",
        404: "OpenAI could not find the requested resource (404). Ask the app owner to check the model name and access.",
        429: "OpenAI returned a usage limit (429). Ask the app owner to check API quota and rate limits before retrying.",
    }
    if isinstance(status, int) and 500 <= status < 600:
        return f"OpenAI reported a server error ({status}). Retry later."
    return messages.get(status, "OpenAI could not complete the analysis. Ask the app owner to investigate.")


def refresh(message):
    st.session_state["notice"] = message
    st.rerun()


def project_form(store, email):
    with st.form("create-project"):
        name = st.text_input("New project name")
        use = st.checkbox("Start with the HPV PARP II framework", value=True)
        if st.form_submit_button("Create project"):
            pid = store.create(email, name, seed() if use else [])
            st.session_state["switch_to"] = pid
            refresh("Project created.")


def dashboard(docs):
    st.header("Fieldwork progress")
    total = len(docs)
    ran = sum(d["rev"] > 0 for d in docs)
    approved = sum(d["status"] == "Approved" for d in docs)
    cols = st.columns(4)
    for col, (label, value) in zip(
        cols,
        [
            ("Transcripts", total),
            ("Analyzed", ran),
            ("Awaiting review", sum(d["status"] == "Awaiting review" for d in docs)),
            ("Approved", approved),
        ],
    ):
        col.metric(label, value)
    st.progress(
        ran / total if total else 0, text=f"{ran} of {total} transcripts analyzed"
    )
    st.caption(
        f"{sum(d['status'] == 'Returned' for d in docs)} returned for revision. Each transcript counts once across reruns."
    )
    if not docs:
        st.info("Your transcript folders will appear here after import.")
        return
    st.subheader("Transcript folders")
    subset = docs
    for col, (field, label) in zip(
        st.columns(4),
        [
            ("state", "State"),
            ("lga", "LGA"),
            ("ward", "Ward"),
            ("group", "Respondent group"),
        ],
    ):
        value = col.selectbox(
            label,
            [None, *sorted({d["meta"][field] for d in subset})],
            format_func=lambda x: "All" if x is None else (x or "Ward unspecified"),
        )
        if value is not None:
            subset = [d for d in subset if d["meta"][field] == value]
    groups = {}
    for d in subset:
        m = d["meta"]
        folder = " / ".join(
            x for x in (m["state"], m["lga"], m["ward"], m["group"]) if x
        )
        groups.setdefault(folder, []).append(
            {
                "Transcript": m["label"],
                "Type": m["method"],
                "Analyst": d["owner"],
                "Status": d["status"],
            }
        )
    for folder, rows in sorted(groups.items()):
        with st.expander(f"{folder}  ·  {len(rows)}"):
            st.dataframe(rows, hide_index=True, width="stretch")


def import_doc(store, email, pid):
    st.header("Import transcript")
    st.caption(
        "DOCX body paragraphs or UTF-8 text. Filename format: State__LGA__[Ward__]Method__Respondent group. Check each proposed field."
    )
    f = st.file_uploader("Transcript", type=["docx", "txt"])
    if not f:
        return
    raw = f.getvalue()
    key = fingerprint(raw)
    suggested = propose_name(f.name)
    fields = ["state", "lga", "ward", "method", "group"]
    meta = {
        k: col.text_input(lbl, val, key=f"{key}-{k}")
        for k, lbl, val, col in zip(
            fields,
            ["State", "LGA", "Ward (optional)", "Interview type", "Respondent group"],
            suggested,
            st.columns(5),
        )
    }
    meta["label"] = st.text_input(
        "Transcript label (use a study ID)", value="T-" + key[:8], key="label" + key
    )
    source = passages(f.name, raw)
    if not source:
        st.warning("No body passages found.")
        return
    st.subheader("Review de-identification")
    st.write(
        "Read every passage, including interviewer turns. Replace identifying words with [redacted], or clear the text to omit the passage. Check names, locations, and combinations of details that identify someone. Correct speaker roles before saving."
    )
    st.caption(
        "Only reviewed text, source references, and the folder fields are saved. The API receives the question/code framework and reviewed passages. Folder fields and filenames stay in the app."
    )
    frame = pd.DataFrame(
        [{k: r[k] for k in ("id", "paragraph", "time", "role", "text")} for r in source]
    )
    with st.form("review-" + key):
        edit = st.data_editor(
            frame,
            disabled=["id", "paragraph", "time"],
            hide_index=True,
            width="stretch",
            row_height=62,
            column_config={
                "role": st.column_config.SelectboxColumn(
                    options=["Respondent", "Interviewer", "Unknown"], required=True
                ),
                "text": st.column_config.TextColumn("Reviewed passage", width="large"),
            },
        )
        ok = st.checkbox(
            "I reviewed all included passages and confirm they are de-identified and may be sent to the OpenAI API."
        )
        if st.form_submit_button("Save reviewed transcript"):
            if not ok or not all(v.strip() for k, v in meta.items() if k != "ward"):
                raise ValueError(
                    "Complete the folder fields, transcript label, and de-identification review."
                )
            clean = approved_passages(source, edit.fillna("").to_dict("records"))
            store.add(email, pid, key, {k: v.strip() for k, v in meta.items()}, clean)
            refresh("Reviewed transcript saved.")


def work(store, email, pid, role, docs, framework, model):
    st.header("Analysis and review")
    if not docs:
        st.info("No transcripts in your workspace yet.")
        return
    lookup = {d["id"]: d for d in docs}
    tid = st.selectbox(
        "Transcript",
        lookup.keys(),
        format_func=lambda k: lookup[k]["meta"]["label"] + " · " + lookup[k]["status"],
    )
    d = store.get(email, pid, tid)
    st.caption(
        " / ".join(
            x
            for x in [d["meta"][k] for k in ["state", "lga", "ward", "method", "group"]]
            if x
        )
    )
    st.write("**Status**", d["status"])
    result = latest(d)
    if result:
        st.caption(
            f"Model: {result.get('model', '')} · {len(result['findings'])} coded links · Source references use the reviewed transcript."
        )
        with st.expander("Coded findings and source passages", expanded=True):
            records = evidence([d])
            if records:
                st.dataframe(
                    [
                        {
                            k: r[k]
                            for k in [
                                "rq_id",
                                "code",
                                "theme",
                                "finding",
                                "quote",
                                "paragraph",
                                "timestamp",
                                "passage",
                            ]
                        }
                        for r in records
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info("No supported findings were identified in this run.")
    with st.expander("Reviewed transcript"):
        st.dataframe(d["passages"], hide_index=True, width="stretch")
    with st.expander("Run and feedback history", expanded=d["status"] == "Returned"):
        for h in reversed(d["history"]):
            st.write(h["at"], h["status"], h["by"])
            if h.get("feedback"):
                st.write(h["feedback"])
    if role == "Analyst":
        active = bool(d["token"]) and d["started"] > time.time() - 3600
        if active:
            st.info("An analysis run is active. Refresh to see the completed version.")
        if st.button(
            "Run OpenAI analysis" if not result else "Run a new analysis version",
            disabled=active or not framework,
            type="primary",
        ):
            api = client()
            token = store.reserve(email, pid, tid, d["rev"])
            bar = st.progress(0)
            try:
                findings = analyze(
                    api,
                    model,
                    d["passages"],
                    framework,
                    lambda n, total: bar.progress(
                        n / total, text=f"Analyzing passage batches · {n}/{total}"
                    ),
                )
                store.event(
                    email,
                    pid,
                    d,
                    "Awaiting review",
                    dict(findings=findings, framework=framework, model=model),
                    token,
                )
            except Exception:
                store.release(email, pid, tid, token)
                raise
            refresh("Analysis submitted for manager review.")
        if d["status"] == "Returned":
            cols = ["rq_id", "code", "passage_id", "quote", "finding"]
            with st.form("revise" + tid + str(d["rev"])):
                edited = st.data_editor(
                    pd.DataFrame(result["findings"], columns=cols),
                    num_rows="dynamic",
                    hide_index=True,
                    width="stretch",
                )
                note = st.text_input("Response to manager")
                if st.form_submit_button("Submit revisions"):
                    checked = check_findings(
                        edited.fillna("").to_dict("records"), d["passages"], framework
                    )
                    store.event(
                        email,
                        pid,
                        d,
                        "Awaiting review",
                        dict(
                            findings=checked,
                            framework=framework,
                            model="Analyst revision",
                            feedback=note,
                        ),
                    )
                    refresh("Revisions submitted.")
    elif role == "Manager" and d["status"] == "Awaiting review":
        with st.form("decision" + tid + str(d["rev"])):
            feedback = st.text_area("Feedback to analyst")
            choice = st.radio(
                "Review decision", ["Approve", "Return for revision"], horizontal=True
            )
            if st.form_submit_button("Save review decision"):
                if choice.startswith("Return") and not feedback.strip():
                    raise ValueError("Describe the revision needed.")
                store.event(
                    email,
                    pid,
                    d,
                    "Approved" if choice == "Approve" else "Returned",
                    dict(feedback=feedback),
                )
                refresh("Review decision saved.")


def synthesis(store, email, pid, role, docs, framework, notes, model):
    st.header("Synthesis and export")
    approved = [
        store.get(email, pid, d["id"]) for d in docs if d["status"] == "Approved"
    ]
    records = evidence([d for d in approved if d["status"] == "Approved"])
    st.caption(
        f"{len(approved)} approved transcripts in your scope. Project synthesis uses approved respondent quotations."
    )
    questions = {r["rq_id"]: r["question"] for r in framework}
    if questions and role != "Analyst":
        rq = st.selectbox(
            "Research question",
            questions.keys(),
            format_func=lambda k: k + " · " + questions[k],
        )
        items = synth_input(records, rq)
        current = digest(items)
        key = f"synthesis-{pid}-{rq}-{current}"
        existing = notes.get(rq, {})
        if existing and existing["digest"] != current:
            st.warning(
                "Approved evidence changed. Review a fresh synthesis before export."
            )
        if items:
            st.dataframe(items, hide_index=True, width="stretch")
            if role == "Manager":
                if st.button("Draft synthesis from approved quotes"):
                    st.session_state[key] = synthesize(
                        client(), model, questions[rq], items
                    )
                    st.session_state.pop("edit-" + key, None)
                initial = st.session_state.get(
                    key,
                    existing.get("claims", [])
                    if existing.get("digest") == current
                    else [],
                )
                data = [
                    dict(
                        statement=c["statement"],
                        evidence_ids=", ".join(c["evidence_ids"]),
                    )
                    for c in initial
                ]
                with st.form("synthform-" + key):
                    edit = st.data_editor(
                        pd.DataFrame(data, columns=["statement", "evidence_ids"]),
                        key="edit-" + key,
                        num_rows="dynamic",
                        hide_index=True,
                        width="stretch",
                    )
                    if st.form_submit_button("Save reviewed synthesis"):
                        claims = [
                            dict(
                                statement=str(r.statement),
                                evidence_ids=[
                                    s.strip()
                                    for s in str(r.evidence_ids).split(",")
                                    if s.strip()
                                ],
                            )
                            for r in edit.fillna("").itertuples()
                        ]
                        validate_claims(claims, items)

                        def save(notes_now):
                            if notes_now.get(rq, {}) != existing:
                                raise ValueError(
                                    "Another reviewer updated this synthesis. Refresh and review."
                                )
                            return {
                                **notes_now,
                                rq: {"digest": current, "claims": claims},
                            }

                        store.update_project(email, pid, "notes", save)
                        refresh("Reviewed synthesis saved.")
            elif existing.get("digest") == current:
                st.write(existing["claims"])
        else:
            st.info("This research question has no approved evidence yet.")
    private_download(
        "Download approved findings (.xlsx)",
        workbook(framework, records, notes),
        "Qualitative_Findings.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def setup_page(store, email, pid, role, framework, domain, docs):
    st.header("Project setup")
    st.subheader("Research questions and codebook")
    st.dataframe(framework, hide_index=True, width="stretch")
    private_download(
        "Download mapped codebook", csv_bytes(framework), "codebook.csv", "text/csv"
    )
    if role != "Manager":
        return
    file = st.file_uploader("Add question-to-code mappings", type=["csv", "docx"])
    if file:
        extra = read_framework(file.name, file.getvalue())
        st.write(f"{len(extra)} mappings ready for import")
        if st.button("Import mappings"):
            store.update_project(
                email, pid, "framework", lambda old: validate([*old, *extra])
            )
            refresh("Mappings imported.")
    st.subheader("Project team")
    st.dataframe(store.members(email, pid), hide_index=True)
    with st.form("member"):
        member = st.text_input("Google Workspace email").strip().lower()
        new_role = st.selectbox("Project role", ["Analyst", "Manager", "Principal"])
        if st.form_submit_button("Save team member"):
            if not re.fullmatch(r"[^@\s]+@" + re.escape(domain), member):
                raise ValueError("Use an email in the configured Workspace domain.")
            store.invite(email, pid, member, new_role)
            refresh("Project membership saved.")
    with st.expander("Clear study data"):
        st.write(
            "Clearing removes every transcript, analysis version, review, and synthesis from this project. The codebook and team remain. Create a new project to keep this study."
        )
        phrase = "CLEAR " + pid[:8]
        typed = st.text_input("Type " + phrase + " to confirm")
        if st.button("Permanently clear study data", disabled=typed != phrase):
            store.clear(email, pid, sorted((d["id"], d["rev"], "") for d in docs))
            st.session_state.clear()
            refresh("Study data cleared.")


def main():
    try:
        domain = st.secrets["WORKSPACE_DOMAIN"].strip().lower()
        url = st.secrets["DATABASE_URL"]
        creators = st.secrets["PROJECT_CREATORS"]
    except (FileNotFoundError, KeyError):
        st.title("Fieldwork")
        st.info(
            "A workspace administrator must configure Google sign-in and the database. See README.md in the deployment package."
        )
        return
    if not st.user.is_logged_in:
        st.title("Fieldwork")
        st.write("Sign in to your qualitative research workspace.")
        if st.button("Continue with Google", type="primary"):
            st.login()
        return
    if st.sidebar.button("Sign out"):
        st.logout()
    email = str(st.user.get("email", "")).lower()
    if (
        not domain
        or st.user.get("hd", "").lower() != domain
        or st.user.get("email_verified") is not True
        or st.user.get("iss")
        not in ("accounts.google.com", "https://accounts.google.com")
        or st.user.get("exp", 0) <= time.time()
    ):
        st.error(
            "Sign in with a current, verified account from the configured Google Workspace."
        )
        return
    store = Store(url, creators)
    projects = store.projects(email)
    st.sidebar.title("Fieldwork")
    if not projects:
        if email in store.creators:
            project_form(store, email)
        else:
            st.info("A project manager must add your account to a project.")
        return
    ids = [p["id"] for p in projects]
    names = {p["id"]: p["name"] for p in projects}
    if "switch_to" in st.session_state:
        st.session_state["project"] = st.session_state.pop("switch_to")
    pid = st.sidebar.selectbox("Project", ids, format_func=names.get, key="project")
    role = next(p["role"] for p in projects if p["id"] == pid)
    st.sidebar.caption(f"{email} · {role}")
    options = [
        "Dashboard",
        *(["Import transcript"] if role == "Analyst" else []),
        "Analysis and review",
        "Synthesis and export",
        "Project setup",
    ]
    page = st.sidebar.radio("Workspace", options)
    if email in store.creators:
        with st.sidebar.expander("New project"):
            project_form(store, email)
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    st.caption(
        names[pid] + "  /  " + ("My work" if role == "Analyst" else "Project-wide view")
    )
    docs = store.list_docs(email, pid)
    framework, notes = store.setup(email, pid)
    model = st.secrets.get("OPENAI_MODEL", "gpt-4.1-mini")
    if page == "Dashboard":
        dashboard(docs)
    elif page == "Import transcript":
        import_doc(store, email, pid)
    elif page == "Analysis and review":
        work(store, email, pid, role, docs, framework, model)
    elif page == "Synthesis and export":
        synthesis(store, email, pid, role, docs, framework, notes, model)
    else:
        setup_page(store, email, pid, role, framework, domain, docs)


try:
    main()
except (ValueError, UnicodeError) as e:
    st.error(str(e))
except OpenAIError as error:
    st.error(f"{openai_error_message(error)} Any previously saved result is preserved.")
except Exception:
    st.error(
        "The operation could not be completed. Check the file format and server configuration, then retry."
    )
