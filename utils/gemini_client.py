"""The one place Gemini clients are created.

google-genai 3.x talks to the Gemini Developer API on `v1` by default; 1.x and 2.x used
`v1beta`. Context caching (used by every legacy stage), some `-preview` models and the
`*-latest` aliases exist only on `v1beta`, so the pipeline pins `v1beta` to keep behaving
as it always has. Set GOOGLE_GENAI_API_VERSION in .env (e.g. `v1`) to choose another version;
the SDK reads that variable itself.
"""

import os

from google import genai
from google.genai import types

DEFAULT_API_VERSION = "v1beta"


def make_client() -> genai.Client:
    if os.getenv("GOOGLE_GENAI_API_VERSION"):
        return genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return genai.Client(api_key=os.getenv("GOOGLE_API_KEY"),
                        http_options=types.HttpOptions(api_version=DEFAULT_API_VERSION))
