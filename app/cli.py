import argparse
import os
from typing import Any, Dict, Optional

try:
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from .pipeline import build_openai_client, extract_info, run_pipeline
from .utils import (
    ensure_dir,
    load_proxy_env_from_bashrc,
    normalize_proxy_env,
    sanitize_filename,
    save_json,
)


def load_settings(path: str = "config/settings.example.toml") -> Dict[str, Any]:
    """
    Load settings, preferring config/settings.toml when present.
    """
    user_path = "config/settings.toml"
    use_path = user_path if os.path.exists(user_path) else path
    with open(use_path, "rb") as f:
        return tomllib.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YouTube → Whisper(large-v3/GPU) → OpenAI校正(Markdown)"
    )
    parser.add_argument("urls", nargs="+", help="YouTubeのURL（複数可）")
    parser.add_argument("--dry-run", action="store_true", help="ダウンロードや校正を行わずinfoのみ保存")
    args = parser.parse_args()

    cfg = load_settings()
    output_dir = cfg.get("output_dir", "Result")
    data_dir = cfg.get("data_dir", "data")
    ensure_dir(output_dir)
    ensure_dir(data_dir)

    hf_cache = os.path.join(data_dir, "hf_cache")
    ensure_dir(hf_cache)
    for key in ("HF_HOME", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "HF_HUB_CACHE"):
        os.environ.setdefault(key, hf_cache)

    load_proxy_env_from_bashrc(
        keys=["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "YTDLP_PROXY"]
    )
    normalize_proxy_env(["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "YTDLP_PROXY"])

    ytdlp_proxy = os.getenv("YTDLP_PROXY")
    cookiefile: Optional[str] = None
    if os.getenv("YTDLP_COOKIES"):
        cookiefile = "/app/cookies.txt" if os.path.exists("/app/cookies.txt") else "cookies.txt"

    if args.dry_run:
        for url in args.urls:
            info = extract_info(url, proxy=ytdlp_proxy, cookiefile=cookiefile)
            title = sanitize_filename(info.get("title") or "untitled")
            channel = sanitize_filename(info.get("channel") or info.get("uploader") or "UnknownChannel")
            ch_dir = os.path.join(output_dir, channel)
            ensure_dir(ch_dir)
            meta_path = os.path.join(ch_dir, f"{title}.meta.json")
            save_json(meta_path, info)
            print(f"[DRY] saved metadata: {meta_path}")
        return

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY が設定されていません。~/.bashrc などで export するか、"
            "docker compose 実行時に環境変数を渡してください。"
        )

    client = build_openai_client(timeout=float(cfg.get("openai_timeout", 120)))

    for url in args.urls:
        run_pipeline(
            url=url,
            cfg=cfg,
            client=client,
            ytdlp_proxy=ytdlp_proxy,
            cookiefile=cookiefile,
        )


if __name__ == "__main__":
    main()
