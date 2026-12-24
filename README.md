# Course Attendance Extractor
Turns scanned attendance sheets into a 19-column table.

## Deploy (free)
1. Upload these files to a new GitHub repo.
2. On share.streamlit.io: Create app, main file path `app.py`.
3. In the app's Settings > Secrets, add: `GEMINI_API_KEY = "your key"`

Only the marks columns and S/No are sent to Gemini. Free-tier content may be
used by Google and seen by reviewers. Never commit real attendance sheets.
