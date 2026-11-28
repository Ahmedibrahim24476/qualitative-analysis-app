"""Project-scoped transactional store. Every public operation receives a signed-in actor."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from framework import validate


class AccessError(ValueError):
    pass


class Store:
    def __init__(self, url, creators=()):
        self.url = url
        self.creators = {c.lower() for c in creators}
        self.pg = url.startswith(("postgresql://", "postgres://"))
        if not self.pg and not url.startswith("sqlite:///"):
            raise ValueError("Choose a PostgreSQL or SQLite database URL.")
        with self.connection() as q:
            for sql in [
                "CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, framework TEXT NOT NULL, notes TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS members (pid TEXT NOT NULL, email TEXT NOT NULL, role TEXT NOT NULL, PRIMARY KEY(pid,email))",
                "CREATE TABLE IF NOT EXISTS transcripts (id TEXT PRIMARY KEY, pid TEXT NOT NULL, owner TEXT NOT NULL, digest TEXT NOT NULL, meta TEXT NOT NULL, passages TEXT NOT NULL, status TEXT NOT NULL, rev INTEGER NOT NULL, token TEXT NOT NULL, started DOUBLE PRECISION NOT NULL, history TEXT NOT NULL, UNIQUE(pid,digest))",
                "CREATE INDEX IF NOT EXISTS transcript_scope ON transcripts(pid,owner)",
            ]:
                q(sql)

    @contextmanager
    def connection(self):
        if self.pg:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.url, row_factory=dict_row)
        else:
            path = self.url[len("sqlite:///") :]
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path, timeout=15)
            conn.row_factory = sqlite3.Row
        try:

            def query(sql, params=()):
                return conn.execute(sql.replace("?", "%s") if self.pg else sql, params)

            yield query
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def projects(self, email):
        with self.connection() as q:
            return [
                dict(r)
                for r in q(
                    "SELECT p.id,p.name,m.role FROM projects p JOIN members m ON m.pid=p.id WHERE m.email=? ORDER BY p.name,p.id",
                    (email,),
                )
            ]

    def create(self, email, name, framework):
        if email not in self.creators or not name.strip():
            raise AccessError(
                "Project creation requires a configured creator and a project name."
            )
        pid = uuid.uuid4().hex
        with self.connection() as q:
            q(
                "INSERT INTO projects VALUES (?,?,?,?)",
                (
                    pid,
                    name.strip(),
                    json.dumps(validate(framework)) if framework else "[]",
                    "{}",
                ),
            )
            q("INSERT INTO members VALUES (?,?,?)", (pid, email, "Manager"))
        return pid

    def role(self, q, email, pid, allowed=None):
        row = q(
            "SELECT role FROM members WHERE pid=? AND email=?", (pid, email)
        ).fetchone()
        if not row or (allowed and row["role"] not in allowed):
            raise AccessError("Your project role does not permit this action.")
        return row["role"]

    def members(self, email, pid):
        with self.connection() as q:
            self.role(q, email, pid, {"Manager"})
            return [
                dict(r)
                for r in q(
                    "SELECT email,role FROM members WHERE pid=? ORDER BY email", (pid,)
                )
            ]

    def invite(self, email, pid, member, role):
        if role not in {"Analyst", "Manager", "Principal"} or member == email:
            raise ValueError("Choose another team member and a valid role.")
        with self.connection() as q:
            self.role(q, email, pid, {"Manager"})
            q(
                "INSERT INTO members VALUES (?,?,?) ON CONFLICT(pid,email) DO UPDATE SET role=excluded.role",
                (pid, member, role),
            )

    def setup(self, email, pid):
        with self.connection() as q:
            role = self.role(q, email, pid)
            row = q(
                "SELECT framework,notes FROM projects WHERE id=?", (pid,)
            ).fetchone()
            return json.loads(row["framework"]), (
                {} if role == "Analyst" else json.loads(row["notes"])
            )

    def update_project(self, email, pid, field, change):
        if field not in ("framework", "notes"):
            raise ValueError("Unknown project field.")
        with self.connection() as q:
            self.role(q, email, pid, {"Manager"})
            before = q(f"SELECT {field} FROM projects WHERE id=?", (pid,)).fetchone()[
                field
            ]
            after = json.dumps(change(json.loads(before)))
            if (
                q(
                    f"UPDATE projects SET {field}=? WHERE id=? AND {field}=?",
                    (after, pid, before),
                ).rowcount
                != 1
            ):
                raise ValueError("Project changed. Refresh and retry.")

    def scope(self, q, email, pid):
        role = self.role(q, email, pid)
        return (
            ("pid=? AND owner=?", (pid, email))
            if role == "Analyst"
            else ("pid=?", (pid,))
        )

    def list_docs(self, email, pid):
        with self.connection() as q:
            where, params = self.scope(q, email, pid)
            return [
                {**dict(r), "meta": json.loads(r["meta"])}
                for r in q(
                    "SELECT id,owner,meta,status,rev FROM transcripts WHERE "
                    + where
                    + " ORDER BY id",
                    params,
                )
            ]

    def add(self, email, pid, digest, meta, passages):
        with self.connection() as q:
            self.role(q, email, pid, {"Analyst"})
            if (
                q(
                    "INSERT INTO transcripts VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(pid,digest) DO NOTHING",
                    (
                        uuid.uuid4().hex,
                        pid,
                        email,
                        digest,
                        json.dumps(meta),
                        json.dumps(passages),
                        "Ready",
                        0,
                        "",
                        0,
                        "[]",
                    ),
                ).rowcount
                != 1
            ):
                raise ValueError("This file could not be added as a new transcript.")

    def get(self, email, pid, tid):
        with self.connection() as q:
            where, params = self.scope(q, email, pid)
            row = q(
                "SELECT * FROM transcripts WHERE " + where + " AND id=?", (*params, tid)
            ).fetchone()
            if not row:
                raise AccessError("Transcript unavailable.")
            return {
                **dict(row),
                **{k: json.loads(row[k]) for k in ["meta", "passages", "history"]},
            }

    def reserve(self, email, pid, tid, rev):
        token = uuid.uuid4().hex
        with self.connection() as q:
            self.role(q, email, pid, {"Analyst"})
            if (
                q(
                    "UPDATE transcripts SET token=?,started=? WHERE pid=? AND id=? AND owner=? AND rev=? AND (token='' OR started<?)",
                    (token, time.time(), pid, tid, email, rev, time.time() - 3600),
                ).rowcount
                != 1
            ):
                raise ValueError(
                    "Another run is active or the transcript changed. Refresh before retrying."
                )
        return token

    def release(self, email, pid, tid, token):
        with self.connection() as q:
            self.role(q, email, pid, {"Analyst"})
            q(
                "UPDATE transcripts SET token='',started=0 WHERE pid=? AND id=? AND owner=? AND token=?",
                (pid, tid, email, token),
            )

    def event(self, email, pid, doc, status, entry, token=""):
        approval = status in {"Approved", "Returned"}
        with self.connection() as q:
            self.role(q, email, pid, {"Manager"} if approval else {"Analyst"})
            if not approval and doc["owner"] != email:
                raise AccessError("Only the owning analyst can submit.")
            if approval and doc["status"] != "Awaiting review":
                raise ValueError("This transcript is not awaiting review.")
            if (
                status == "Awaiting review"
                and not token
                and doc["status"] != "Returned"
            ):
                raise ValueError("A fresh run or a returned submission is required.")
            entry = {
                **entry,
                "status": status,
                "by": email,
                "at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            }
            history = json.dumps(doc["history"] + [entry])
            if (
                q(
                    "UPDATE transcripts SET status=?,history=?,rev=rev+1,token='',started=0 WHERE pid=? AND id=? AND rev=? AND token=?",
                    (status, history, pid, doc["id"], doc["rev"], token),
                ).rowcount
                != 1
            ):
                raise ValueError(
                    "The transcript changed. Refresh and review the current version."
                )

    def clear(self, email, pid, expected):
        with self.connection() as q:
            self.role(q, email, pid, {"Manager"})
            current = sorted(
                (r["id"], r["rev"], r["token"])
                for r in q("SELECT id,rev,token FROM transcripts WHERE pid=?", (pid,))
            )
            if current != expected or any(t for _, _, t in current):
                raise ValueError(
                    "Work has changed or a run is active. Refresh before clearing."
                )
            for tid, rev, _ in current:
                if (
                    q(
                        "DELETE FROM transcripts WHERE pid=? AND id=? AND rev=? AND token=''",
                        (pid, tid, rev),
                    ).rowcount
                    != 1
                ):
                    raise ValueError("Work changed. Refresh before clearing.")
            q("UPDATE projects SET notes='{}' WHERE id=?", (pid,))
