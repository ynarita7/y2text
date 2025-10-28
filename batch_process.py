import os
import sys
from pathlib import Path

from app.cli import load_settings
from app.pipeline import (
    extract_info,
    download_audio,
    transcribe_with_whisper,
    build_openai_client,
    proofread_markdown,
)
from app.utils import ensure_dir, sanitize_filename, save_json


def process(urls):
    cfg = load_settings()
    data_dir = cfg.get("data_dir", "data")
    output_dir = cfg.get("output_dir", "Result")
    target_language = cfg.get("target_language", "auto")
    openai_model = cfg.get("openai_model", "gpt-4o-mini")
    openai_timeout = float(cfg.get("openai_timeout", 120))
    whisper_model = cfg.get("whisper_model", "large-v3")
    vad_filter = bool(cfg.get("vad_filter", True))
    beam_size = int(cfg.get("beam_size", 5))
    temperature = float(cfg.get("temperature", 0.0))

    cookiefile = None
    if os.getenv("YTDLP_COOKIES"):
        cookiefile = "/app/cookies.txt"

    proxy = os.getenv("YTDLP_PROXY")

    client = build_openai_client(timeout=openai_timeout)

    for url in urls:
        url = url.strip()
        if not url:
            continue

        info = extract_info(url, proxy=proxy, cookiefile=cookiefile)
        title = sanitize_filename(info.get("title") or "untitled")
        channel = sanitize_filename(info.get("channel") or info.get("uploader") or "UnknownChannel")
        print(f"[BATCH] {channel} / {title}")

        channel_dir = Path(output_dir) / channel
        ensure_dir(channel_dir)

        audio_dir = Path(data_dir) / channel / info["id"]
        ensure_dir(audio_dir)

        audio_path, info_dl = download_audio(
            url=url,
            out_dir=str(audio_dir),
            proxy=proxy,
            cookiefile=cookiefile,
        )

        raw_text, segments, whisper_info = transcribe_with_whisper(
            audio_path=audio_path,
            model_size=whisper_model,
            device="cuda",
            compute_type="float16",
            vad_filter=vad_filter,
            beam_size=beam_size,
            temperature=temperature,
            language=None if target_language.lower() == "auto" else target_language,
        )

        md = proofread_markdown(
            client=client,
            raw_text=raw_text,
            video_title=title,
            channel=channel,
            model=openai_model,
            target_language=target_language,
            chunk_index=1,
            chunk_total=1,
        )

        md_path = channel_dir / f"{title}.md"
        raw_path = channel_dir / f"{title}.raw.txt"
        meta_path = channel_dir / f"{title}.meta.json"

        md_path.write_text(md, encoding="utf-8")
        raw_path.write_text(raw_text, encoding="utf-8")

        meta = {
            "source_url": url,
            "video_id": info.get("id"),
            "title": info.get("title"),
            "channel": info.get("channel") or info.get("uploader"),
            "uploader": info.get("uploader"),
            "upload_date": info.get("upload_date"),
            "duration": info.get("duration"),
            "whisper": whisper_info,
            "segments_count": len(segments),
        }
        save_json(str(meta_path), meta)
        print(f"[BATCH-OK] {md_path}")


if __name__ == "__main__":
    urls: list[str] = []
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            path = Path(arg)
            if path.exists():
                urls.extend(line.strip() for line in path.read_text(encoding='utf-8').splitlines())
            else:
                urls.append(arg)
    else:
        urls = [line.strip() for line in sys.stdin]
    process(urls)
