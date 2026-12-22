"""Where the pipeline keeps its data files.

By default everything lives in `data/` inside this project:

    data/input/    Critical Mention CSVs (and data/input/<year>/ day files + manifest)
    data/output/   results: <filename>.sqlite and <filename>_dialogues.xlsx

Set DIARIZATION_DATA_DIR in .env to keep them somewhere else, e.g. a shared workspace
folder outside the repository. A relative path is taken from the project folder:

    DIARIZATION_DATA_DIR=../../data/broadcast-diarization

.env is loaded here, not only in the entry scripts, because some modules read these paths
when they are imported, before the scripts call load_dotenv().
"""

import os

from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(REPO_ROOT, ".env"))


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


DATA_DIR = _resolve(os.getenv("DIARIZATION_DATA_DIR") or "data")
INPUT_DIR = os.path.join(DATA_DIR, "input")
OUTPUT_DIR = os.path.join(DATA_DIR, "output")
