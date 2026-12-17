# Clipping application (yt-dlp + ClipsAI) with a Videos Library

Setup (once)
    cp .env.example .env && chmod 600 .env     # then put your HF_TOKEN in .env
    python3 hfcheck.py                         # verifies token + HF connection, never prints it

Run / restart
    python3 dashboard.py                       # open http://127.0.0.1:8000
    (stop with Ctrl+C, start again with the same command; the library is kept)

Where things are stored (all local, nothing is ever published)
    runs/<job>/clips/*.mp4, runs/<job>/thumbs/*.jpg   the files
    data/library.db                                   folders, statuses, metadata
Back up both folders to back up your library.

Token handling: read from .env / environment only, passed to the clipping process
via its environment, never sent to the browser, never in API responses, redacted
from logs. .env is git-ignored.
