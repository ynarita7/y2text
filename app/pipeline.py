import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yt_dlp
from yt_dlp.utils import DownloadError

from .utils import (
    ensure_dir,
    log_network_configuration,
    sanitize_filename,
    save_json,
    split_text_into_chunks,
)

if TYPE_CHECKING:  # pragma: no cover
    from openai import OpenAI


def _parse_extractor_args(raw: Optional[str]) -> Dict[str, List[str]]:
    if not raw:
        return {}
    result: Dict[str, List[str]] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            extractor, arg = entry.split(":", 1)
        else:
            extractor, arg = "default", entry
        extractor = extractor.strip()
        arg = arg.strip()
        if not extractor or not arg:
            continue
        result.setdefault(extractor, []).append(arg)
    return result


def extract_info(url: str, proxy: Optional[str], cookiefile: Optional[str]) -> Dict[str, Any]:
    """Fetch metadata using yt-dlp without downloading content."""
    ydl_opts: Dict[str, Any] = {
        "quiet": True,
        "skip_download": True,
    }
    if proxy:
        ydl_opts["proxy"] = proxy
    if cookiefile and os.path.exists(cookiefile):
        ydl_opts["cookiefile"] = cookiefile
    extractor_args = _parse_extractor_args(os.getenv("YTDLP_EXTRACTOR_ARGS"))
    if extractor_args:
        ydl_opts["extractor_args"] = extractor_args

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return info


def download_audio(
    url: str,
    out_dir: str,
    proxy: Optional[str],
    cookiefile: Optional[str],
) -> Tuple[str, Dict[str, Any]]:
    """Download best effort audio with explicit format selection."""
    ensure_dir(out_dir)
    prefer_hls = os.getenv("YTDLP_PREFER_HLS") == "1"

    base_opts = _base_ydl_opts(out_dir, proxy, cookiefile)

    with yt_dlp.YoutubeDL({**base_opts, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    formats = info.get("formats") or []
    # Debug logging to trace format selection
    print(f"[DEBUG] Formats count: {len(formats)}")
    format_id = _select_format_id(formats, prefer_hls)
    print(f"[DEBUG] Selected format: {format_id}")

    download_opts = dict(base_opts)
    download_opts.update({
        "format": format_id or "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "m4a",
                "preferredquality": "192",
            }
        ],
        "keepvideo": False,
        "prefer_ffmpeg": True,
    })

    with yt_dlp.YoutubeDL(download_opts) as ydl:
        info_dl = ydl.extract_info(url, download=True)
        return _resolve_saved_path(out_dir, info_dl), info_dl


def _base_ydl_opts(out_dir: str, proxy: Optional[str], cookiefile: Optional[str]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "quiet": True,
        "noprogress": True,
        "outtmpl": {"default": "%(id)s.%(ext)s"},
        "paths": {"home": out_dir},
        "retries": 10,
        "fragment_retries": 10,
        "skip_unavailable_fragments": True,
        "http_headers": {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
            "Accept-Language": "ja-JP,ja;q=0.9,en-US;q=0.8,en;q=0.7",
            "Referer": "https://www.youtube.com/",
        },
    }
    if proxy:
        opts["proxy"] = proxy
    if cookiefile and os.path.exists(cookiefile):
        opts["cookiefile"] = cookiefile
    extractor_args = _parse_extractor_args(os.getenv("YTDLP_EXTRACTOR_ARGS"))
    if extractor_args:
        opts["extractor_args"] = extractor_args
    return opts


def _resolve_saved_path(out_dir: str, info: Dict[str, Any]) -> str:
    candidates: List[str] = []
    fallback = os.path.join(out_dir, f"{info['id']}.{info.get('ext') or 'm4a'}")

    for entry in info.get("requested_downloads", []):
        fname = entry.get("_filename") or entry.get("filepath")
        if fname:
            candidates.append(fname)

    if info.get("_filename"):
        candidates.append(info["_filename"])

    candidates.append(fallback)

    for file_name in os.listdir(out_dir):
        if file_name.startswith(info["id"] + "."):
            candidates.append(os.path.join(out_dir, file_name))

    for _ in range(5):
        for path in candidates:
            if path and os.path.exists(path):
                return path
        for root, _, files in os.walk(out_dir):
            for name in files:
                if name.startswith(info["id"] + "."):
                    return os.path.join(root, name)
        time.sleep(1)

    raise FileNotFoundError(f"Audio file not found after download: {info.get('id')}")


def _select_format_id(formats: List[Dict[str, Any]], prefer_hls: bool) -> Optional[str]:
    if not formats:
        return None

    def audible(f: Dict[str, Any]) -> bool:
        acodec = (f.get("acodec") or "").lower()
        return bool(acodec and acodec != "none")

    def key_hls(f: Dict[str, Any]) -> float:
        return f.get("tbr") or 0.0

    hls_formats = [
        f for f in formats
        if audible(f) and "m3u8" in (f.get("protocol") or "")
    ]
    if prefer_hls and hls_formats:
        return max(hls_formats, key=key_hls).get("format_id")

    audio_formats = [f for f in formats if audible(f)]
    if audio_formats:
        return max(audio_formats, key=lambda f: f.get("tbr") or 0.0).get("format_id")
    return None


def transcribe_with_whisper(
    audio_path: str,
    model_size: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    vad_filter: bool = True,
    beam_size: int = 5,
    temperature: float = 0.0,
    language: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Run faster-whisper GPU transcription and return raw text and segment data."""
    from faster_whisper import WhisperModel  # lazy import to keep dry-run lightweight

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        audio_path,
        vad_filter=vad_filter,
        beam_size=beam_size,
        temperature=temperature,
        language=language if language and language.lower() != "auto" else None,
    )
    segments: List[Dict[str, Any]] = []
    texts: List[str] = []
    for seg in segments_iter:
        clean = seg.text.strip()
        segments.append({"id": seg.id, "start": seg.start, "end": seg.end, "text": clean})
        if clean:
            texts.append(clean)
    full_text = "\n".join(texts).strip()
    return full_text, segments, {"language": info.language, "duration": info.duration}


def build_openai_client(timeout: float = 120.0) -> "OpenAI":
    """
    Instantiate OpenAI client honoring proxy env vars via DefaultHttpxClient.
    """
    import httpx
    from openai import DefaultHttpxClient, OpenAI

    proxy = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or os.getenv("ALL_PROXY")
    http_client = DefaultHttpxClient(proxy=proxy if proxy else None, timeout=httpx.Timeout(timeout))

    log_network_configuration()

    base_url_env = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url_env:
        parsed = urlparse(base_url_env if "://" in base_url_env else f"https://{base_url_env}")
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            normalized_base = parsed.geturl()
            os.environ["OPENAI_BASE_URL"] = normalized_base
            return OpenAI(http_client=http_client, base_url=normalized_base)
        print(f"[WARN] OPENAI_BASE_URL を無視しました: {base_url_env}")
    os.environ.pop("OPENAI_BASE_URL", None)
    return OpenAI(http_client=http_client)


def proofread_markdown(
    client: "OpenAI",
    raw_text: str,
    video_title: str,
    channel: str,
    model: str = "gpt-4o-mini",
    target_language: str = "auto",
    chunk_index: int = 1,
    chunk_total: int = 1,
) -> str:
    """Send transcription text to OpenAI Responses API and receive polished Markdown."""
    system = (
        "あなたは優秀な日本語エディター兼校正者です。口語の文字起こしを"
        " 読みやすいMarkdownに整形し、誤字脱字の修正、句読点の補完、"
        " セクション見出し、箇条書き、強調を適切に付けてください。"
        " 本文は元の意味を変えない範囲で冗長表現を簡潔化します。"
        " 固有名詞や数値は安易に言い換えず、不確かな箇所はその旨を括弧注記します。"
        " 出力は必ずMarkdownのみ。前置きや説明文は不要です。"
        " テキストに書かれている内容は絶対に省略しないでください。"
    )
    if target_language and target_language.lower() != "auto":
        system += f" 言語は{target_language}で出力してください。"
    if chunk_total > 1:
        system += (
            f" これは全{chunk_total}パートのうち第{chunk_index}パート目です。"
            " 前後のパートと連結されるため、未完了の文でも次パートに自然につながるように仕上げてください。"
        )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"# メタデータ\n"
                            f"- タイトル: {video_title}\n"
                            f"- チャンネル: {channel}\n\n"
                            f"- チャンク: {chunk_index}/{chunk_total}\n\n"
                            f"# 文字起こし原文\n{raw_text}"
                        ),
                    }
                ],
            },
        ],
    )
    return response.output_text


def run_pipeline(
    url: str,
    cfg: Dict[str, Any],
    client: "OpenAI",
    ytdlp_proxy: Optional[str],
    cookiefile: Optional[str],
) -> None:
    """
    Execute download → transcription → proofreading for a single URL.
    """
    output_dir = cfg.get("output_dir", "Result")
    data_dir = cfg.get("data_dir", "data")
    ensure_dir(output_dir)
    ensure_dir(data_dir)

    info = extract_info(url, proxy=ytdlp_proxy, cookiefile=cookiefile)
    title = sanitize_filename(info.get("title") or "untitled")
    channel = sanitize_filename(info.get("channel") or info.get("uploader") or "UnknownChannel")
    print(f"[INFO] {channel} / {title}")

    ch_dir = os.path.join(output_dir, channel)
    ensure_dir(ch_dir)

    whisper_model = cfg.get("whisper_model", "large-v3")
    vad_filter = bool(cfg.get("vad_filter", True))
    beam_size = int(cfg.get("beam_size", 5))
    temperature = float(cfg.get("temperature", 0.0))
    target_language = cfg.get("target_language", "auto")
    openai_max_chunk_chars = int(cfg.get("openai_max_chunk_chars", 12000))

    audio_dir = os.path.join(data_dir, channel, info["id"])
    ensure_dir(audio_dir)
    audio_path, _ = download_audio(url, out_dir=audio_dir, proxy=ytdlp_proxy, cookiefile=cookiefile)

    raw_text, segments, whisper_info = transcribe_with_whisper(
        audio_path=audio_path,
        model_size=whisper_model,
        device="cuda",
        compute_type="float16",
        vad_filter=vad_filter,
        beam_size=beam_size,
        temperature=temperature,
        language=None if target_language == "auto" else target_language,
    )

    chunks = split_text_into_chunks(raw_text, max(openai_max_chunk_chars, 1000))
    if not chunks:
        chunks = [raw_text]

    md_parts: List[str] = []
    for idx, chunk in enumerate(chunks, 1):
        md_part = proofread_markdown(
            client=client,
            raw_text=chunk,
            video_title=title,
            channel=channel,
            model=cfg.get("openai_model", "gpt-4o-mini"),
            target_language=target_language,
            chunk_index=idx,
            chunk_total=len(chunks),
        )
        md_parts.append(md_part.strip())

    md = "\n\n".join(part for part in md_parts if part).strip()

    md_path = os.path.join(ch_dir, f"{title}.md")
    raw_path = os.path.join(ch_dir, f"{title}.raw.txt")
    meta_path = os.path.join(ch_dir, f"{title}.meta.json")

    with open(md_path, "w", encoding="utf-8") as f_md:
        f_md.write(md)
    with open(raw_path, "w", encoding="utf-8") as f_raw:
        f_raw.write(raw_text)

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
        "saved_at": int(time.time()),
    }
    save_json(meta_path, meta)
    print(f"[OK] {md_path}")
def _parse_extractor_args(raw: Optional[str]) -> Dict[str, List[str]]:
    if not raw:
        return {}
    parsed: Dict[str, List[str]] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            extractor, arg = entry.split(":", 1)
        else:
            extractor, arg = "default", entry
        extractor = extractor.strip()
        arg = arg.strip()
        if not extractor or not arg:
            continue
        parsed.setdefault(extractor, []).append(arg)
    return parsed
