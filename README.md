# yt2md-whisper

YouTubeリンクを入力すると、`faster-whisper` (Whisper **large-v3**) をGPUで稼働させて文字起こしし、OpenAI APIでMarkdownとして校正します。  
結果は `Result/<チャンネル名>/<動画タイトル>.md` をはじめとした複数ファイルとして保存されます。

## 要件
- NVIDIA GPU (例: RTX ADA 6000) + NVIDIA Container Toolkit
- Docker 24+
- OpenAI API Key（互換プロキシでも可）

## セットアップ
```bash
cp .env.example .env        # OPENAI_API_KEY などを設定
docker compose build
```

## 使い方
```bash
# 単発URL
docker compose run --rm app https://www.youtube.com/watch?v=dQw4w9WgXcQ

# 複数URLも可
docker compose run --rm app URL1 URL2 URL3

# 情報だけ確認（ダウンロード/推論なし）
docker compose run --rm app --dry-run URL
```

## 出力
- `Result/<チャンネル名>/<動画タイトル>.md` … OpenAI校正済みMarkdown
- `Result/<チャンネル名>/<動画タイトル>.raw.txt` … Whisper生文字起こし
- `Result/<チャンネル名>/<動画タイトル>.meta.json` … メタデータ（URLや推論情報など）
- 中間データは `data/` 以下に保存されます

## プロキシ/クッキー
- `~/.bashrc` に `export HTTP_PROXY=...` などを記述しておくと、実行時に自動で読み取られて OpenAI SDK / httpx のプロキシ設定へ反映されます。
- `YTDLP_PROXY` も同様に `.bashrc` で設定してください（`http://` / `socks5://` など）。`.env` に記載する必要はありません。
- Docker ビルド時にも同じ環境変数が利用されるため、`docker compose build` を実行するシェルで `source ~/.bashrc` しておくか、該当変数がエクスポートされていることを確認してください。
- 認証動画等でクッキーを使う場合は `YTDLP_COOKIES=1` など任意の値を設定し、ホスト側に `cookies.txt` を用意してください。Compose で `/app/cookies.txt` としてマウントされます。
- Hugging Face のモデルキャッシュは `data/hf_cache/` 以下に保存されます。十分な空き容量がある場所を `./data` にマウントしてください。

## 設定
`config/settings.example.toml` を `config/settings.toml` にコピーして編集すると、モデル名やビーム幅、タイムアウトなどをカスタマイズできます。

主なキー:
- `openai_model`: 校正に使うモデル（例: `gpt-4o-mini`）
- `whisper_model`: faster-whisper のモデルサイズ（既定は `large-v3`）
- `target_language`: `auto`（自動判定）または固定言語
- `output_dir` / `data_dir`: 保存先ディレクトリ
- `openai_max_chunk_chars`: OpenAI 校正時に1リクエストへ渡す最大文字数。長時間動画は複数チャンクに分割して順次校正します。

## 開発メモ
- Python依存は `uv` で管理します。`uv sync` で仮想環境を再構築できます。
- Lint/型チェック用に `ruff` と `mypy` を dev dependency に追加しています。

## 免責
本ツールは利用規約や著作権を遵守できるコンテンツでのみ利用してください。権利を保持する、または権利者の明示的な許諾がある動画だけを対象にしてください。
