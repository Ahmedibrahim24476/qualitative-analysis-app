"""Offline regression checks for access, the external payload and RQ-based exports."""

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest
from analysis import (
    Coding,
    analyze,
    check_findings,
    digest,
    evidence,
    synth_input,
    synthesize,
    validate_claims,
)
from exports import workbook
from framework import read_framework
from storage import AccessError, Store
from transcripts import approved_passages, fingerprint, passages, propose_name

ROOT = Path(__file__).parent
M, A, B, P = ["m@team.org", "a@team.org", "b@team.org", "p@team.org"]
META = dict(
    state="Bayelsa",
    lga="Sagbama",
    ward="",
    method="KII",
    group="OIC",
    label="Interview 01",
)
TEXT = b"[00:00:00 - 00:02:00]\nI: Where did the team go? R: My name is Example Name. We went to schools.\n"


class Pilot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.url = os.environ.get(
            "QUAL_TEST_DB", "sqlite:///" + self.tmp.name + "/study.sqlite"
        )
        self.s = Store(self.url, [M])
        self.f = read_framework("mapped.csv", (ROOT / "hpv_framework.csv").read_bytes())
        self.pid = self.s.create(M, "Pilot " + Path(self.tmp.name).name, self.f)
        for who, role in [(A, "Analyst"), (B, "Analyst"), (P, "Principal")]:
            self.s.invite(M, self.pid, who, role)
        self.raw = passages("sample.txt", TEXT)
        self.clean = approved_passages(self.raw, self.raw)
        self.s.add(A, self.pid, fingerprint(TEXT), META, self.clean)
        self.tid = self.s.list_docs(A, self.pid)[0]["id"]
        self.item = dict(
            rq_id="RQ2",
            code="DEL_SCHOOL",
            passage_id=self.clean[-1]["id"],
            quote="We went to schools.",
            finding="A respondent reported school visits.",
        )

    def test_groq_analysis_and_synthesis(self):
        api = Mock()

        def reply(payload):
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload))
            )])

        claim = {"statement": "The respondent described school visits.", "evidence_ids": ["E-1"]}
        api.chat.completions.create.side_effect = [
            reply({"findings": [self.item]}), reply({"claims": [claim]})
        ]
        for_model = "openai/gpt-oss-20b"
        findings = analyze(api, for_model, self.clean, self.f, provider="groq")
        self.assertEqual(findings[0]["quote"], self.item["quote"])
        items = [{"id": "E-1", "quote": self.item["quote"], "code": self.item["code"]}]
        self.assertEqual(synthesize(api, for_model, "Where?", items, provider="groq"), [claim])
        for call in api.chat.completions.create.call_args_list:
            self.assertTrue(call.kwargs["response_format"]["json_schema"]["strict"])
        api.responses.parse.assert_not_called()

    def test_scope(self):
        self.assertFalse(self.s.list_docs(B, self.pid))
        self.assertEqual(len(self.s.list_docs(P, self.pid)), 1)
        with self.assertRaises(AccessError):
            self.s.get(B, self.pid, self.tid)
        with self.assertRaises(AccessError):
            self.s.update_project(P, self.pid, "notes", lambda _: {})
        with self.assertRaises(AccessError):
            self.s.members(A, self.pid)
        with self.assertRaises(AccessError):
            self.s.list_docs("outsider@team.org", self.pid)
        other = self.s.create(M, "Second", self.f)
        with self.assertRaises(AccessError):
            self.s.list_docs(A, other)
        with self.assertRaises(AccessError):
            self.s.clear(A, self.pid, [])
        self.s.update_project(
            M, self.pid, "notes", lambda n: {"secret": "project synthesis"}
        )
        self.assertEqual(self.s.setup(B, self.pid)[1], {})

    def test_source_checks(self):
        self.assertEqual(
            propose_name("Bayelsa__Sagbama__Ward Five__FGD__Caregivers.docx"),
            ["Bayelsa", "Sagbama", "Ward Five", "FGD", "Caregivers"],
        )
        self.assertEqual(
            propose_name(
                "Bayelsa_Sagbama_FGD WITH SAGBAMA OUT OF SCHOOL GIRLS.aac.docx"
            )[-1],
            "OUT OF SCHOOL GIRLS",
        )
        self.assertNotIn("Example Name", json.dumps(self.clean))
        with self.assertRaises(ValueError):
            approved_passages(
                self.raw, [self.raw[0], {**self.raw[1], "text": "invented passage"}]
            )
        for change in [
            dict(rq_id="RQ1"),
            dict(quote="unsupported"),
            dict(passage_id=self.clean[0]["id"]),
        ]:
            with self.assertRaises(ValueError):
                check_findings([{**self.item, **change}], self.clean, self.f)
        with self.assertRaises(ValueError):
            validate_claims([dict(statement="A claim", evidence_ids=["absent"])], [])
        with self.assertRaises(ValueError):
            self.s.add(A, self.pid, fingerprint(TEXT), META, self.clean)

    def test_review_export_and_reset(self):
        doc = self.s.get(A, self.pid, self.tid)
        token = self.s.reserve(A, self.pid, self.tid, doc["rev"])
        with self.assertRaises(ValueError):
            self.s.reserve(A, self.pid, self.tid, doc["rev"])
        api = Mock()
        api.responses.parse.return_value = SimpleNamespace(
            output_parsed=Coding(findings=[self.item])
        )
        findings = analyze(api, "test-model", self.clean, self.f)
        payload = api.responses.parse.call_args.kwargs
        self.assertFalse(payload["store"])
        self.assertNotIn("Example Name", payload["input"])
        self.assertNotIn("Sagbama", payload["input"])
        entry = dict(findings=findings, model="test", framework=self.f)
        self.s.event(A, self.pid, doc, "Awaiting review", entry, token)
        doc = self.s.get(M, self.pid, self.tid)
        with self.assertRaises(AccessError):
            self.s.event(P, self.pid, doc, "Approved", {})
        self.s.event(M, self.pid, doc, "Returned", {"feedback": "Clarify finding."})
        with self.assertRaises(ValueError):
            self.s.event(M, self.pid, doc, "Approved", {})
        self.s.event(
            A, self.pid, self.s.get(A, self.pid, self.tid), "Awaiting review", entry
        )
        self.s.event(M, self.pid, self.s.get(M, self.pid, self.tid), "Approved", {})
        records = evidence([self.s.get(P, self.pid, self.tid)])
        items = synth_input(records, "RQ2")
        claims = [
            dict(
                statement="School visits were reported.", evidence_ids=[items[0]["id"]]
            )
        ]
        validate_claims(claims, items)
        notes = {"RQ2": dict(digest=digest(items), claims=claims)}
        w = load_workbook(io.BytesIO(workbook(self.f, records, notes)))
        self.assertTrue(all(f"RQ{i}" in w for i in range(1, 7)))
        self.assertIn("School visits", w["RQ2"]["B2"].value)
        self.assertEqual(w["All Evidence"]["B2"].value, self.item["quote"])
        self.assertEqual(w["All Evidence"].max_row, 2)
        stale = load_workbook(io.BytesIO(workbook(self.f, [], notes)))
        self.assertEqual(stale["Synthesis"].max_row, 1)
        self.assertEqual(len(self.s.list_docs(M, self.pid)), 1)
        self.s.clear(M, self.pid, [(self.tid, 4, "")])
        self.assertFalse(self.s.list_docs(M, self.pid))
        self.assertEqual(self.s.setup(M, self.pid)[0], self.f)

    def app(self, who, domain="team.org"):
        a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        a.secrets.update(
            dict(
                WORKSPACE_DOMAIN="team.org", PROJECT_CREATORS=[M], DATABASE_URL=self.url
            )
        )
        a.user.update(
            dict(
                is_logged_in=True,
                iss="https://accounts.google.com",
                hd=domain,
                email=who,
                email_verified=True,
                exp=time.time() + 3600,
            )
        )
        a.run()
        if a.selectbox and any(e.label == "Project" for e in a.selectbox):
            next(e for e in a.selectbox if e.label == "Project").set_value(
                self.pid
            ).run()
        return a

    def test_upload_run_review_through_ui(self):
        a = self.app(B)
        a.secrets["AI_PROVIDER"] = "openai"
        a.secrets["OPENAI_API_KEY"] = "test-only"
        next(r for r in a.radio if r.label == "Workspace").set_value(
            "Import transcript"
        ).run()
        data = b"I: Where did staff visit? R: Staff visited a school."
        a.file_uploader[0].upload(
            "Bayelsa__Sagbama__KII__LIO.txt", data, "text/plain"
        ).run()
        next(c for c in a.checkbox if c.label.startswith("I reviewed")).check()
        next(b for b in a.button if b.label == "Save reviewed transcript").click().run()
        self.assertFalse(a.error.values)
        next(r for r in a.radio if r.label == "Workspace").set_value(
            "Analysis and review"
        ).run()
        sample = {**self.item, "passage_id": "P1.2", "quote": "Staff visited a school."}
        fake = Mock()
        fake.responses.parse.return_value = SimpleNamespace(
            output_parsed=Coding(findings=[sample])
        )
        next(c for c in a.checkbox if c.label.startswith("I may send")).check().run()
        with patch("openai.OpenAI", return_value=fake):
            next(b for b in a.button if b.label == "Run OpenAI analysis").click().run()
        self.assertFalse(a.error.values)
        self.assertEqual(self.s.list_docs(B, self.pid)[0]["status"], "Awaiting review")
        m = self.app(M)
        next(r for r in m.radio if r.label == "Workspace").set_value(
            "Analysis and review"
        ).run()
        target = self.s.list_docs(B, self.pid)[0]["id"]
        next(x for x in m.selectbox if x.label == "Transcript").set_value(target).run()
        next(b for b in m.button if b.label == "Save review decision").click().run()
        self.assertFalse(m.error.values)
        self.assertEqual(self.s.get(B, self.pid, target)["status"], "Approved")
        next(r for r in m.radio if r.label == "Workspace").set_value(
            "Synthesis and export"
        ).run()
        next(x for x in m.selectbox if x.label == "Research question").set_value(
            "RQ2"
        ).run()
        self.assertFalse(m.error.values)
        self.assertTrue(m.get("iframe"))

    def test_select_groq_ui_uses_only_groq_key(self):
        app = self.app(A)
        app.secrets["GROQ_API_KEY"] = "groq-test-only"
        app.secrets["OPENAI_API_KEY"] = "unused-test-key"
        next(r for r in app.radio if r.label == "Workspace").set_value("Analysis and review").run()
        provider = next(s for s in app.selectbox if s.label == "AI provider")
        self.assertEqual(provider.value, "qwen")
        self.assertEqual(len(provider.options), 3)
        provider.set_value("groq").run()
        picker = next(s for s in app.selectbox if s.label == "Groq model")
        self.assertEqual(picker.value, "openai/gpt-oss-20b")
        picker.set_value("openai/gpt-oss-120b").run()
        run = next(b for b in app.button if b.label == "Run Groq analysis")
        self.assertTrue(run.disabled)
        next(c for c in app.checkbox if c.label.startswith("I may send")).check().run()
        fake = Mock()
        fake.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content=json.dumps({"findings": [self.item]})))]
        )
        with patch("openai.OpenAI", return_value=fake) as make_client:
            next(b for b in app.button if b.label == "Run Groq analysis").click().run()
        self.assertFalse(app.error.values)
        self.assertEqual(make_client.call_args.kwargs["api_key"], "groq-test-only")
        self.assertEqual(make_client.call_args.kwargs["base_url"], "https://api.groq.com/openai/v1")
        event = self.s.get(A, self.pid, self.tid)["history"][-1]
        self.assertEqual((event["provider"], event["model"]), ("groq", "openai/gpt-oss-120b"))
        fake.responses.parse.assert_not_called()

    def test_local_qwen_result_through_ui(self):
        from analysis import qwen_coding_job, read_qwen_result
        from qwen_local import run
        doc = self.s.get(A, self.pid, self.tid)
        job = qwen_coding_job(self.pid, doc, self.f)
        path = Path(self.tmp.name) / "job.json"
        path.write_text(json.dumps(job))
        def fake(_, task):
            return {"findings": [self.item] if task["rq_id"] == "RQ2" else []}
        result = run(path, infer=fake).read_bytes()
        with self.assertRaises(ValueError):
            read_qwen_result(qwen_coding_job(self.pid, {**doc, "rev": doc["rev"]+1}, self.f), result)
        a = self.app(A)
        next(r for r in a.radio if r.label == "Workspace").set_value("Analysis and review").run()
        next(f for f in a.file_uploader if f.label == "Completed Qwen result").upload(
            "sample.result.json", result, "application/json").run()
        next(b for b in a.button if b.label == "Import Qwen result").click().run()
        self.assertFalse(a.error.values)
        stored = self.s.get(A, self.pid, self.tid)
        self.assertEqual(stored["status"], "Awaiting review")
        self.assertEqual(stored["history"][-1]["provider"], "qwen")

    def test_local_synthesis_resume(self):
        from analysis import qwen_synthesis_job, read_qwen_result
        from qwen_local import run
        items = [{"id": str(i), "quote": "a" * 2400} for i in range(7)]
        job = qwen_synthesis_job(self.pid, "RQ2", "Where?", items)
        path = Path(self.tmp.name) / "job.json"
        path.write_text(json.dumps(job))
        calls = []
        def infer(_, task):
            calls.append(task["evidence"][0]["id"])
            if len(calls) == 2:
                raise OSError("Interrupted")
            return {"claims": [{"statement": "Example", "evidence_ids": [calls[-1]]}]}
        with self.assertRaises(OSError):
            run(path, infer)
        output = run(path, infer).read_bytes()
        self.assertEqual(calls.count("0"), 1)
        self.assertEqual(len(read_qwen_result(job, output)), len(job["tasks"]))
        damaged = json.loads(output)
        damaged["results"][0]["claims"][0]["evidence_ids"] = ["unrelated"]
        with self.assertRaises(ValueError):
            read_qwen_result(job, json.dumps(damaged))

    def test_role_dashboards(self):
        for who, expected in [(A, "1"), (B, "0"), (P, "1"), (M, "1")]:
            a = self.app(who)
            self.assertFalse(a.error.values)
            self.assertEqual(a.metric[0].value, expected)
            nav = next(r for r in a.radio if r.label == "Workspace")
            self.assertEqual("Import transcript" in nav.options, who in [A, B])
            nav.set_value("Synthesis and export").run()
            self.assertFalse(a.error.values)
            self.assertTrue(a.get("iframe"))
        denied = self.app(A, "other.org")
        self.assertTrue(denied.error.values)
        self.assertFalse(denied.metric)


if __name__ == "__main__":
    unittest.main()
