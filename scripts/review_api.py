"""Read the optional paid review service settings only on explicit live runs."""
from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
from urllib.parse import urlsplit


ORIGIN = "LIBRARIAN_API_ORIGIN"
KEY = "LIBRARIAN_API_KEY"
DOTENV = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class ReviewAPI:
    origin: str
    key: str = field(repr=False)

    @property
    def chat_url(self):
        return self.origin + "/v1/chat/completions"

    @property
    def pricing_url(self):
        return self.origin + "/api/pricing"


@lru_cache(maxsize=1)
def paid_api():
    # Keep the destination and its credential together. Never send a key from
    # one configuration to a host selected by another.
    settings = {k: os.environ[k] for k in (ORIGIN, KEY) if k in os.environ}
    if not settings and DOTENV.is_file():
        for line in DOTENV.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() in (ORIGIN, KEY):
                settings[name.strip()] = value.strip().strip("\"'")
    origin = settings.get(ORIGIN, "").strip()
    key = settings.get(KEY, "").strip()
    if not origin or not key:
        raise RuntimeError(f"Set both {ORIGIN} and {KEY} for paid review requests")
    try:
        url = urlsplit(origin)
        valid = (url.scheme == "https" and url.hostname and url.username is None
                 and url.path in ("", "/") and not url.query and not url.fragment
                 and (url.port is None or url.port > 0)
                 and not any(c.isspace() or c in "\\?#" for c in origin))
    except ValueError:
        valid = False
    if not valid:
        raise RuntimeError(f"{ORIGIN} must be an HTTPS origin without credentials or a path")
    return ReviewAPI(origin.rstrip("/"), key)
