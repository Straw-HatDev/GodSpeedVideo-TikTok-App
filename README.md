# Multi-Agent TikTok Drafts Workflow (24/7 Cloud)

Send raw videos from your phone to Telegram, choose which TikTok account(s) to target via an interactive button menu, let dedicated per-account AI agents edit and format each clip uniquely, and automatically deliver scheduled drafts to your **TikTok Inbox** 24/7.

---

## Architecture

```
Phone Video ──▶ Telegram Bot (Interactive Menu: Account -> Theme -> Schedule)
                    │
                    ▼
           AgentOrchestrator
     ┌──────────────┼──────────────┐
     ▼              ▼              ▼
  face_a         face_b        account_c
  (Agent 1)      (Agent 2)      (Agent 3)
  Caption-only   Caption-only   Overlays +
  Warm look      Cool look      Subtitles
  Smooth cuts    Punchy cuts    Dynamic edits
  No overlap     Staggered +3h  Safe-zone ASS
     └──────────────┼──────────────┘
                    ▼
          FFmpeg Vertical 9:16 Render
          (Original Voice Kept -14 LUFS)
                    │
                    ▼
         SQLite Queue (/data/workflow.db)
                    │
                    ▼  (24/7 Cloud Scheduler)
       TikTok Content Posting Inbox API
     (/v2/post/publish/inbox/video/init/)
                    │
                    ├──▶ TikTok Mobile Inbox Draft (Add Trending Sound)
                    └──▶ Telegram 1-Tap Copyable Caption + Hashtags Ping
```

---

## How the 3 Per-Account Agents Differ

Defined in `config/accounts.json`:

| Account ID | Role | Visual Themes | On-Screen Text & Subtitles | Post Copy & Differentiation |
| :--- | :--- | :--- | :--- | :--- |
| `face_a` | **Face Account 1** (Warm Storyteller) | `warm_cinematic`, `crisp_studio`, `clean_minimal` | **None** (`caption_only`) | Story-driven caption + dedicated hashtags |
| `face_b` | **Face Account 2** (Sharp Analyst) | `cool_editorial`, `moody_contrast`, `bright_daylight` | **None** (`caption_only`) | Fast jump-cuts/tight zoom, distinct theme, **0% hashtag overlap**, and **+3h staggered schedule** vs `face_a` |
| `account_c` | **Account 3** (Dynamic Visual + Captions) | `bold_pop`, `neon_highlight`, `editorial_frame` | **Hook Overlays + Burned-in Subtitles** (`overlays_and_subtitles`) | Rendered inside TikTok's 1080×1920 safe zone + post caption/hashtags |

### Important TikTok Inbox Drafts API Behavior
- TikTok's `/v2/post/publish/inbox/video/init/` endpoint (`video.upload` scope) uploads **video only** to your account's TikTok Inbox drafts—TikTok does not accept `title` or `caption` fields on Inbox draft uploads.
- Because you also pick **trending sounds manually inside TikTok Drafts**, when the 24/7 scheduler delivers a video to an account's TikTok Inbox, it immediately sends a **ready-to-post Telegram notification** containing a **1-tap copyable caption + hashtags block**. Open your TikTok Inbox notification, tap in your trending sound, paste the caption, and post.

---

## Setup Guide

### 1. Create a Telegram Bot
1. Message `@BotFather` on Telegram and run `/newbot` to get `TELEGRAM_BOT_TOKEN`.
2. Message `@userinfobot` (or similar) to get your numeric Telegram user ID and set `TELEGRAM_ALLOWED_USER_IDS`.

### 2. Get a Gemini API Key (Full AI Video Editing)
1. Create an API key in Google AI Studio and set `GEMINI_API_KEY` (default model: `gemini-3.5-flash-lite`).
2. `GeminiVideoAIProvider` inspects your raw phone video, trims pauses/stumbles into jump-cuts, adjusts zoom/crop framing, picks a visual theme from that account's pool, writes differentiated captions/hashtags, and generates timed overlays + subtitles for `account_c`.

### 3. Configure a TikTok Developer App
1. Create an app on the [TikTok Developer Portal](https://developers.tiktok.com/).
2. Enable **Content Posting API** with the **`video.upload`** scope (Inbox / Draft uploads do **not** require the stricter `video.publish` direct-post audit).
3. Add your cloud callback URL as a Redirect URI:
   ```
   https://your-cloud-domain.example.com/auth/tiktok/callback
   ```
4. Copy `Client Key` (`TIKTOK_CLIENT_KEY`) and `Client Secret` (`TIKTOK_CLIENT_SECRET`).

---

## 24/7 Cloud Deployment

### Option A: Railway (Recommended — Persistent Volume + Docker)
1. Push this directory to a Git repo and create a new Railway project from it (`railway.toml` and `Dockerfile` are preconfigured).
2. Attach a persistent volume mounted at `/data`.
3. Add all environment variables from `.env.example` (set `PUBLIC_BASE_URL` and `TIKTOK_REDIRECT_URI` to your Railway HTTPS domain).

### Option B: Render
1. Deploy as a Blueprint using `render.yaml` (includes a 10 GB persistent disk at `/data` and `/health` health check).
2. Fill in the secret environment variables in the Render dashboard.

### Option C: Docker VPS (Supports >20 MB Phone Videos)
Telegram's standard cloud Bot API caps bot downloads at **20 MB**. If your phone clips are larger:
1. Obtain `TELEGRAM_API_ID` and `TELEGRAM_API_HASH` from https://my.telegram.org.
2. Add them to `.env` along with:
   ```env
   TELEGRAM_API_BASE_URL=http://telegram-bot-api:8081/bot
   TELEGRAM_FILE_BASE_URL=http://telegram-bot-api:8081/file/bot
   ```
3. Launch both services together:
   ```bash
   docker compose --profile large-files up -d --build
   ```

---

## Connecting All 3 TikTok Accounts (OAuth)

Once deployed, run `/accounts` in Telegram or open these 3 links in your browser (logging into each respective TikTok account when prompted):
- `https://your-cloud-domain.example.com/auth/tiktok/start/face_a`
- `https://your-cloud-domain.example.com/auth/tiktok/start/face_b`
- `https://your-cloud-domain.example.com/auth/tiktok/start/account_c`

TikTok OAuth tokens and rotated refresh tokens are persisted atomically in `/data/workflow.db`.

---

## Local Verification (Tests)

Run the offline unit test suite (requires only Python 3.11+ stdlib):
```powershell
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
```
