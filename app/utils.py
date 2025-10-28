import json
import os
import re
import shlex
import subprocess
import unicodedata
from typing import Iterable, Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit


def sanitize_filename(name: str, max_bytes: int = 160) -> str:
    """Normalize and remove prohibited characters while keeping UTF-8 names."""
    s = unicodedata.normalize("NFKC", name)
    s = re.sub(r'[\\/*?:"<>|]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    b = s.encode("utf-8")
    if len(b) > max_bytes:
        s = b[:max_bytes].decode("utf-8", errors="ignore")
    return s or "untitled"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_proxy_env_from_bashrc(
    keys: Optional[Iterable[str]] = None,
    path: Optional[str] = None,
) -> None:
    """
    Source ~/.bashrc (by default) and pull specified proxy variables into os.environ.
    This allows users to manage proxy settings in their shell config instead of .env.
    """
    if not keys:
        return
    bashrc_path = os.path.expanduser(path or "~/.bashrc")
    if not os.path.exists(bashrc_path):
        return

    key_list = " ".join(shlex.quote(k) for k in keys)
    script = (
        f"source {shlex.quote(bashrc_path)} >/dev/null 2>&1 || true; "
        f"for key in {key_list}; do "
        "if [ -n \"${!key}\" ]; then printf '%s=%s\\0' \"$key\" \"${!key}\"; fi; "
        "done"
    )

    try:
        proc = subprocess.run(
            ["bash", "-lc", script],
            check=False,
            capture_output=True,
        )
    except OSError:
        return

    stdout = proc.stdout.decode("utf-8", errors="ignore")
    for entry in stdout.split("\0"):
        if not entry or "=" not in entry:
            continue
        key, value = entry.split("=", 1)
        if value:
            os.environ[key] = normalize_proxy_value(value) if key.endswith("_PROXY") else value


def normalize_proxy_value(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return value
    if "://" not in value:
        return f"http://{value}"
    return value.rstrip("/")


def normalize_proxy_env(keys: Iterable[str]) -> None:
    for key in keys:
        if key in os.environ and os.environ[key]:
            os.environ[key] = normalize_proxy_value(os.environ[key])


def mask_url_for_log(url: Optional[str]) -> str:
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if not parts.scheme or not parts.netloc:
            return url
        netloc = parts.hostname or ""
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return url


def log_network_configuration() -> None:
    base = mask_url_for_log(os.getenv("OPENAI_BASE_URL"))
    http_proxy = mask_url_for_log(os.getenv("HTTP_PROXY"))
    https_proxy = mask_url_for_log(os.getenv("HTTPS_PROXY"))
    all_proxy = mask_url_for_log(os.getenv("ALL_PROXY"))
    print(f"[INFO] OPENAI_BASE_URL: {base or '(default)'}")
    print(f"[INFO] HTTP_PROXY: {http_proxy or '(not set)'}")
    print(f"[INFO] HTTPS_PROXY: {https_proxy or '(not set)'}")
    print(f"[INFO] ALL_PROXY: {all_proxy or '(not set)'}")


def split_text_into_chunks(text: str, max_chars: int) -> List[str]:
    """
    Split text into chunks not exceeding max_chars, preferring paragraph boundaries.
    Falls back to hard splits when a single paragraph exceeds the limit.
    """
    normalized = text.strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0

    for para in paragraphs:
        para_len = len(para)
        sep_len = 2 if current else 0

        if para_len > max_chars:
            flush_current()
            start = 0
            while start < para_len:
                end = start + max_chars
                chunks.append(para[start:end])
                start = end
            continue

        if current_len + sep_len + para_len <= max_chars:
            current.append(para)
            current_len += sep_len + para_len
        else:
            flush_current()
            current.append(para)
            current_len = para_len

    flush_current()
    return chunks
