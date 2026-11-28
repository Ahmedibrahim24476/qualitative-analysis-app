# Deploy Fieldwork on Streamlit Community Cloud

This edition puts the entry point and dependencies at the repository root. It includes the six-question HPV framework. Hosting is free on Streamlit Community Cloud. Neon Free can hold project records within its quotas. OpenAI bills API usage separately. You can launch and test sign-in, roles, transcript import and persistence with an empty OpenAI key.

## 1. Upload the app to GitHub

Create a private GitHub repository, e.g. qualitative-analysis-app. Extract this ZIP. Upload only its contents, including the .streamlit configuration directory and .gitignore. The repository home should show app.py, requirements.txt and hpv_framework.csv together. Keep raw transcripts and real credentials out of the repository. You upload study material through the running app.

## 2. Create the database

In Neon, choose the Free plan and create a PostgreSQL project in a region approved by your team for reviewed study text. Open Connect and copy the PostgreSQL connection string for this database, including the password and SSL parameters. The application creates its tables when an authorized Workspace user first signs in.

## 3. Choose the app address and set up Google

In Streamlit Community Cloud, connect GitHub and grant access to the private repository. Choose Create app, select the repo, select its branch, and enter app.py. Pick an available subdomain and copy the resulting HTTPS app URL. If you deploy before filling in secrets, the app shows a setup notice.

In the organization's Google Cloud project, open Google Auth Platform. Configure Branding and Audience for your Workspace, using the Internal audience when available. Under Clients, create a Web application client. Add the exact app URL followed by /oauth2callback as an authorized redirect URI. Copy the client ID and client secret for the next step. A redirect_uri_mismatch means the Google entry and the app setting differ. Compare the full scheme, hostname and path.

## 4. Configure Streamlit

In Advanced settings, choose Python 3.12. Open cloud-secrets.example.toml from the ZIP and paste its template into the Secrets field. You can also use Settings > Secrets after creating the app.

| Setting | Value to enter privately in Streamlit |
| --- | --- |
| WORKSPACE_DOMAIN | The organization's Google Workspace domain, e.g. example.org |
| PROJECT_CREATORS | The first project manager's Workspace email, inside the array |
| DATABASE_URL | The Neon PostgreSQL connection string, including SSL options |
| OPENAI_API_KEY | Leave empty for the initial test. To run live coding or AI synthesis, enter a funded project key or a key with available credits. |
| auth.redirect_uri | The same full callback URL registered with Google |
| auth.cookie_secret | A random secret generated and stored privately. With Python, run python -c "import secrets; print(secrets.token_urlsafe(48))" |
| auth.client_id and auth.client_secret | Credentials for the Google Web application client |

Keep server_metadata_url as provided. Select Deploy or save updated settings. Follow the build logs until the sign-in screen appears. Confirm private visibility in Sharing. If the platform asks for access, add the team as app viewers there. Inside Fieldwork, the manager assigns their project roles separately. One Community Cloud private app can contain multiple Fieldwork projects.

## 5. Verify the pilot

1. Sign in as the configured creator, create the HPV study and add team members under Project setup.
2. Use two different Workspace analyst accounts in separate browser profiles. Upload a short synthetic interview as the first analyst. Confirm that their dashboard shows one transcript and the second analyst sees zero. A manager and a principal should see one.
3. Restart the app and confirm the saved record still exists. This checks the live database connection and persistence before study uploads.
4. When ready for metered AI usage, add your OpenAI key in Streamlit Secrets. Analyze the synthetic interview, return a finding for revision, approve it, and download the workbook. Check the quotation and evidence ID against the source and the appropriate RQ sheet.
5. On the hosted system, upload sends the original document to Streamlit for parsing before the de-identification screen. Where only de-identified files may reach the host, redact the Word or text file before upload. The app sends the analyst-reviewed text to OpenAI when analysis is requested.

APP_GUIDE.md describes coding, folder labels, synthesis and review. Its Docker and local secrets instructions relate to the original self-hosted edition. For this deployment, use the steps above.

Provider documentation: [Streamlit deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [private sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) · [Google login](https://docs.streamlit.io/develop/tutorials/authentication/google) · [Neon Free](https://neon.com/pricing) · [OpenAI billing](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform).
