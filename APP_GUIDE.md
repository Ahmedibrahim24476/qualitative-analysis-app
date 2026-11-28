# Fieldwork | Qualitative analysis pilot

A Streamlit workspace for teams coding interviews and focus groups against research questions. The included HPV PARP II framework has six questions and 39 eligible question/code pairs across 35 distinct codes. The eight SUB_ entries inherit the POP_UNDERSERVED mapping under RQ1. Review the included CSV if the study uses different inheritance rules. Participant transcripts are supplied separately by the study team.

## Run locally

Use Python 3.12. From this folder:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
```

On Windows use `.venv\Scripts\activate` and `copy` for the last two platform-specific commands. Configure the private secrets file before starting.

1. Create a Google OAuth **Web application** client for your Workspace. Set its audience to internal where available. Register the exact redirect URI, e.g. `http://localhost:8501/oauth2callback` for localhost or `https://YOUR-HOST/oauth2callback` for the deployed service.
2. Set the Google client ID and secret, the exact Workspace domain, and a strong cookie secret. One way to generate the cookie secret is `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
3. Set PROJECT_CREATORS to the Workspace email addresses allowed to create projects. The creator becomes that project's manager. An ordinary account must have membership in a project. Set the server's OpenAI key and a model available to your API project that supports Responses structured outputs. Keep secrets in the host's secret store or a privately mounted secrets.toml file.
4. Run `streamlit run app.py`. Sign in with Google, create a project, and add staff in Project setup. Sign in as an assigned analyst for transcript upload and analysis.

Google configuration: <https://docs.streamlit.io/develop/api-reference/user/st.login> and <https://developers.google.com/identity/openid-connect/openid-connect>. API format: <https://developers.openai.com/api/docs/guides/structured-outputs>.

## Shared deployment

The included Dockerfile uses port 8501. Build with `docker build -t fieldwork .`. Mount the configured secrets file at `/app/.streamlit/secrets.toml` readable by the fieldwork user. For a shared host, set DATABASE_URL to a persistent managed PostgreSQL URL, e.g. `postgresql://USER:PASSWORD@HOST:5432/DB?sslmode=require`. Provision a database and schema for the app and a database account with table/index creation and read/write privileges. The app initializes its own tables. Keep database backups and set retention to your study policy. A clear operation removes rows in the active database and does not erase backups or previous downloads.

Expose HTTPS and WebSocket support on your chosen host. Start with one application instance for this pilot. Analysis runs inside the active Streamlit process. Set host timeouts for long interviews. A process interruption preserves the last committed analysis. A reserved run expires after an hour. For larger batches, move long jobs to a durable worker before scaling out. SQLite is available for a single-host trial with a persistent writable volume. An ephemeral container filesystem is unsuitable for the study database.

## Pilot workflow

1. Create the project with the HPV framework, or start blank. Upload a mapped CSV in Project setup using columns `rq_id,question,code,description,theme`. Repeat a code on another row to make it eligible for another question. Upload additions with new descriptions and mappings. The supplied Word codebook layout is also supported. Conflicting definitions are flagged. Existing runs keep their own framework snapshots.
2. Analysts upload DOCX or UTF-8 TXT files. Use `State__LGA__Method__Group.docx` or `State__LGA__Ward__Method__Group.docx`. Spaces within these fields are supported. The app also proposes fields for the supplied Bayelsa filenames. Correct ambiguous locations and groups in the preview. The folder browser uses these metadata fields.
3. Review **all** source turns on the import page, including interviewer turns and any earlier unlabeled lines. Conventional I/R labels, numbered respondents, timestamps and mixed-speaker paragraphs are split locally. DOCX body paragraphs and TXT lines retain their original numbers. Tables and images are outside the transcript import format. Speaker labels may need correction for other transcription styles.
4. Inspect the text for identifying details. Automatic masks cover some contact details and introductions. Manually replace other identifiers with `[redacted]` or omit a turn by clearing it. Use the local Word file to consult an original masked passage. Only the attested text is persisted. Reviewed interviewer passages provide context. Unknown speakers are excluded from API analysis. The app sends the approved passage text, anonymous source references, roles and study framework to OpenAI with `store=False`. It sends no filename, staff identity or folder metadata. Review your OpenAI project settings separately for the applicable service retention terms.
5. Run analysis. Each proposed quote must match its reviewed respondent passage and its code must be eligible for the stated question. Managers inspect and approve or return the transcript with comments. Analysts can edit individual findings after a return and resubmit. Reanalysis creates another version. A zero-finding result can also go through review.
6. Managers draft and verify a synthesis per question from approved evidence. Each statement cites evidence IDs. A changed evidence set invalidates the earlier saved synthesis for export. The Excel workbook contains Read Me, RQ Overview, Synthesis, Findings Matrix, one tab for each question, All Evidence and Code Coverage. All Evidence stores each distinct quotation once. RQ sheets show every eligible coding link. An empty question sheet indicates no approved findings in the download scope.
7. Managers and principals see project progress. Principals have read and export access. Analysts see only their own transcripts, feedback and approved evidence exports. Managers alone can change memberships, review, save project synthesis and clear study data. A new project starts a fresh dashboard. Clearing requires the project-specific confirmation text.

## Verification

With dependencies installed, run `python -m unittest -v test_pilot`. The tests use a temporary database, simulated signed-in users and deterministic model responses. Use the real host, Google OAuth client and OpenAI project key for the final sign-in, model-quality and download acceptance run. A suitable first review is the Sagbama OIC interview, RQ2 and DEL_SCHOOL: check that a report of school delivery is distinguished from a claim about acceptability.
