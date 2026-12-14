"""Zero-touch 3-account auto-distributor for Video Hub & Telegram clips.

Creates 3 subtly unique variants per incoming video (one per TikTok account):
  1. Account 1: normal speed (1.000x) + subtle warm lighting lift
  2. Account 2: microly slower (0.985x) + subtle cool crisp lighting
  3. Account 3: microly faster (1.015x) + subtle punchy contrast lighting
Each variant gets a distinct classic TikTok white-bubble header title overlay,
distinct caption, and disjoint account-specific hashtags, then is automatically
scheduled for posting with zero manual option menus.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import shutil
import subprocess
import textwrap
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from tiktok_workflow.config import AccountsConfig, AppSettings
from tiktok_workflow.models import (
    AccountProfile,
    JobStatus,
    PublishTarget,
    VideoJob,
    resolve_timezone,
    utc_now,
)
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.video_editor import _get_render_lock, probe_video_duration

logger = logging.getLogger(__name__)

NotifyCallback = Callable[[int, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """Subtle per-account speed & lighting differentiation profile."""

    label: str
    speed: float
    lighting_filter: str
    lighting_label: str


# Exactly 3 micro-differentiated profiles: normal, microly slower, microly faster
ACCOUNT_VARIANT_SPECS: tuple[VariantSpec, ...] = (
    VariantSpec(
        label="normal (1.00x)",
        speed=1.000,
        lighting_filter="eq=brightness=0.015:contrast=1.03:saturation=1.04,colorbalance=rs=0.02:rh=0.02",
        lighting_label="warm_soft",
    ),
    VariantSpec(
        label="micro-slow (0.985x)",
        speed=0.985,
        lighting_filter="eq=brightness=0.008:contrast=1.05:saturation=1.02,colorbalance=bs=0.02:bh=0.02",
        lighting_label="cool_crisp",
    ),
    VariantSpec(
        label="micro-fast (1.015x)",
        speed=1.015,
        lighting_filter="eq=brightness=-0.008:contrast=1.06:saturation=1.06",
        lighting_label="punch_contrast",
    ),
)

_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "DejaVuSans-Bold.ttf",
)


def _load_bold_font(size: int) -> Any:
    from PIL import ImageFont

    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_tiktok_white_bubble_png(header_text: str, output_png: Path) -> Path:
    """Render a classic TikTok rounded white-bubble header overlay PNG (1080x1920 RGBA)."""
    from PIL import Image, ImageDraw

    canvas_w, canvas_h = 1080, 1920
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    clean = " ".join((header_text or "").strip().split())
    if not clean:
        img.save(output_png, "PNG")
        return output_png

    font = _load_bold_font(54)
    # Wrap to at most 3 crisp lines that comfortably fit inside TikTok's 1080px safe width
    lines = textwrap.wrap(clean, width=22)[:3]
    pad_x = 30
    pad_y = 14
    radius = 22
    line_gap = 6
    top_y = 215  # Classic TikTok top-safe header position

    cur_y = top_y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        box_w = text_w + pad_x * 2
        box_h = text_h + pad_y * 2
        x0 = (canvas_w - box_w) // 2
        y0 = cur_y
        x1 = x0 + box_w
        y1 = y0 + box_h

        # Subtle drop shadow for crisp separation on bright frames
        draw.rounded_rectangle(
            (x0, y0 + 4, x1, y1 + 4),
            radius=radius,
            fill=(0, 0, 0, 55),
        )
        # Classic TikTok solid white rounded bubble
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=radius,
            fill=(255, 255, 255, 250),
        )
        # Bold black text centered inside the bubble
        text_x = x0 + pad_x - bbox[0]
        text_y = y0 + pad_y - bbox[1]
        draw.text((text_x, text_y), line, font=font, fill=(17, 17, 17, 255))
        cur_y = y1 + line_gap

    output_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_png, "PNG")
    return output_png


def _has_audio_stream(video_path: Path) -> bool:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "default=nw=1:nk=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return bool(res.stdout.strip())
    except Exception:
        return True


def _render_variant_sync(
    *,
    source_path: Path,
    header_png: Path,
    output_mp4: Path,
    spec: VariantSpec,
) -> float:
    """Apply micro speed adjustment, subtle lighting filter, and white-bubble header via FFmpeg."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_audio = _has_audio_stream(source_path)

    v_stages = [
        "scale=1080:1920:force_original_aspect_ratio=increase",
        "crop=1080:1920",
        "setsar=1",
        spec.lighting_filter,
    ]
    if abs(spec.speed - 1.0) > 0.0005:
        v_stages.append(f"setpts=(PTS-STARTPTS)/{spec.speed:.5f}")
    else:
        v_stages.append("setpts=PTS-STARTPTS")
    v_stages.append("fps=30")

    v_chain = f"[0:v]{','.join(v_stages)}[vbase];[vbase][1:v]overlay=0:0:shortest=1[vout]"

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-loop",
        "1",
        "-i",
        str(header_png),
    ]

    if has_audio:
        a_stages = ["asetpts=PTS-STARTPTS"]
        if abs(spec.speed - 1.0) > 0.0005:
            a_stages.append(f"atempo={spec.speed:.5f}")
        a_stages.append("aformat=sample_rates=44100:channel_layouts=stereo")
        filter_complex = f"{v_chain};[0:a]{','.join(a_stages)}[aout]"
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ]
        )
    else:
        cmd.extend(
            [
                "-filter_complex",
                v_chain,
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-an",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ]
        )

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0 or not output_mp4.exists():
        raise RuntimeError(f"FFmpeg variant render failed: {(proc.stderr or '')[-400:]}")

    return probe_video_duration(output_mp4)


def _normalize_hashtag(tag: str) -> str:
    cleaned = "".join(ch for ch in tag.strip() if ch.isalnum() or ch == "_")
    return f"#{cleaned.lower()}" if cleaned else ""


def _generate_copy_variants(
    *,
    title: str,
    caption_hint: str,
    accounts: list[AccountProfile],
    gemini_api_key: str,
    gemini_model: str,
) -> dict[str, dict[str, Any]]:
    """Generate distinct header_title, caption, and non-overlapping hashtags for all 3 accounts."""
    clean_title = (title or "Watch this before you scroll").strip()
    clean_hint = (caption_hint or clean_title).strip()

    # Try Gemini first for punchy, tailored 3-account copy
    if gemini_api_key.strip():
        try:
            from google import genai
            from google.genai import types

            acc_lines = []
            for acc in accounts:
                acc_lines.append(
                    f"- account_id: {acc.account_id} | name: {acc.display_name} | "
                    f"tone: {acc.tone} | hashtag_pool: {', '.join(acc.hashtag_pool)}"
                )
            prompt = (
                "Generate 3 DISTINCT TikTok post packages for the same video across 3 accounts.\n"
                "RULES:\n"
                "- Each account MUST get a DIFFERENT short punchy header_title (3-7 words, classic TikTok top bubble).\n"
                "- Each account MUST get a DIFFERENT caption (1-2 punchy sentences matching its tone).\n"
                "- Each account MUST get 4-5 hashtags drawn from its own hashtag_pool + topic tags, "
                "with ZERO overlapping hashtags between any two accounts.\n"
                f"\nVIDEO TITLE: {clean_title}\n"
                f"VIDEO SUMMARY / CONTEXT: {clean_hint[:500]}\n"
                "\nACCOUNTS:\n"
                + "\n".join(acc_lines)
                + "\n\nReturn strict JSON mapping each account_id to "
                '{"header_title": "...", "caption": "...", "hashtags": ["#tag1", "#tag2", ...]}.'
            )

            client = genai.Client(api_key=gemini_api_key.strip())
            resp = client.models.generate_content(
                model=gemini_model or "gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.85,
                ),
            )
            raw_text = (getattr(resp, "text", None) or "").strip()
            if raw_text:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict) and all(a.account_id in parsed for a in accounts):
                    used_tags: set[str] = set()
                    result: dict[str, dict[str, Any]] = {}
                    for idx, acc in enumerate(accounts):
                        entry = parsed[acc.account_id]
                        hdr = str(entry.get("header_title") or clean_title).strip()[:65]
                        cap = str(entry.get("caption") or clean_hint).strip()[:260]
                        raw_tags = entry.get("hashtags") or []
                        unique_tags: list[str] = []
                        for t in raw_tags:
                            nt = _normalize_hashtag(str(t))
                            if nt and nt not in used_tags and nt not in unique_tags:
                                unique_tags.append(nt)
                                used_tags.add(nt)
                        # Top up from account's own hashtag_pool if needed
                        for t in acc.hashtag_pool:
                            if len(unique_tags) >= 5:
                                break
                            nt = _normalize_hashtag(t)
                            if nt and nt not in used_tags and nt not in unique_tags:
                                unique_tags.append(nt)
                                used_tags.add(nt)
                        result[acc.account_id] = {
                            "header_title": hdr,
                            "caption": cap,
                            "hashtags": unique_tags[:5],
                        }
                    return result
        except Exception as exc:
            logger.warning("Gemini 3-account copy generation failed, using deterministic fallback: %s", exc)

    # Deterministic fallback: 3 distinct headers, captions, and completely disjoint hashtag sets
    header_templates = (
        "{title}",
        "Nobody talks about this: {short}",
        "The hard truth on {short}",
    )
    caption_templates = (
        "{title}. Most people realize this way too late — save this for later.",
        "Read that again. {title} changes everything once it clicks.",
        "Unpopular opinion: {title}. Agree or disagree in the comments.",
    )
    short_title = " ".join(clean_title.split()[:5])
    used_tags: set[str] = set()
    fallback: dict[str, dict[str, Any]] = {}
    for idx, acc in enumerate(accounts):
        hdr = header_templates[idx % len(header_templates)].format(
            title=clean_title, short=short_title
        )[:65]
        cap = caption_templates[idx % len(caption_templates)].format(title=clean_title)[:260]
        tags: list[str] = []
        for t in acc.hashtag_pool:
            nt = _normalize_hashtag(t)
            if nt and nt not in used_tags and nt not in tags:
                tags.append(nt)
                used_tags.add(nt)
            if len(tags) >= 5:
                break
        fallback[acc.account_id] = {
            "header_title": hdr,
            "caption": cap,
            "hashtags": tags,
        }
    return fallback


class AutoDistributor:
    """Zero-touch 3-account variant renderer & automatic TikTok scheduler."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        storage: WorkflowStorage,
        accounts_config: AccountsConfig,
        notify_callback: NotifyCallback | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.accounts_config = accounts_config
        self.notify_callback = notify_callback

    def _default_chat_id(self) -> int:
        if self.settings.telegram_allowed_user_ids:
            return min(self.settings.telegram_allowed_user_ids)
        return 0

    def _compute_next_slot(
        self,
        account: AccountProfile,
        account_index: int,
        reserved_utc: list[datetime],
    ) -> datetime:
        """Pick the next open staggered posting time for an account."""
        tz = resolve_timezone(self.settings.default_timezone)
        now_utc = utc_now()
        min_gap = timedelta(hours=max(1, int(self.accounts_config.min_stagger_hours)))

        # Gather existing scheduled jobs so we never stack posts on top of each other
        existing_times: list[datetime] = list(reserved_utc)
        for job in self.storage.list_jobs(limit=60):
            if job.status in (JobStatus.APPROVED, JobStatus.UPLOADING):
                try:
                    dt = datetime.fromisoformat(job.scheduled_at)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    existing_times.append(dt.astimezone(timezone.utc))
                except ValueError:
                    continue

        preferred_hours = sorted(account.preferred_post_hours or [12, 18])
        local_now = now_utc.astimezone(tz)
        # Check upcoming preferred hours over the next 14 days
        for day_offset in range(0, 14):
            day_base = (local_now + timedelta(days=day_offset)).replace(
                minute=account_index * 10 % 60, second=0, microsecond=0
            )
            for hr in preferred_hours:
                cand_local = day_base.replace(hour=int(hr) % 24)
                cand_utc = cand_local.astimezone(timezone.utc)
                if cand_utc <= now_utc + timedelta(minutes=2):
                    continue
                if all(abs((cand_utc - taken).total_seconds()) >= min_gap.total_seconds() for taken in existing_times):
                    return cand_utc

        # Fallback: space out by min_stagger_hours from latest scheduled slot
        latest = max(existing_times) if existing_times else now_utc
        return max(now_utc + timedelta(minutes=5), latest + min_gap)

    async def ingest_and_schedule(
        self,
        *,
        source_path: Path,
        title: str = "",
        caption_hint: str = "",
        chat_id: int | None = None,
        user_id: int | None = None,
        source_label: str = "Video Hub",
    ) -> list[VideoJob]:
        """Generate 3 subtly unique variants and auto-schedule all 3 TikTok accounts."""
        accounts = list(self.accounts_config.accounts.values())[:3]
        if not accounts:
            raise ValueError("No TikTok accounts configured in accounts.json")

        target_chat = int(chat_id) if chat_id is not None else self._default_chat_id()
        target_user = int(user_id) if user_id is not None else target_chat
        batch_id = f"auto-{uuid.uuid4().hex[:10]}"
        display_title = (title or source_path.stem.replace("_", " ")).strip()

        copy_map = await asyncio.to_thread(
            _generate_copy_variants,
            title=display_title,
            caption_hint=caption_hint,
            accounts=accounts,
            gemini_api_key=self.settings.gemini_api_key,
            gemini_model=self.settings.gemini_model,
        )

        created_jobs: list[VideoJob] = []
        summary_lines: list[str] = []
        reserved_utc: list[datetime] = []
        tz = resolve_timezone(self.settings.default_timezone)

        for idx, account in enumerate(accounts):
            spec = ACCOUNT_VARIANT_SPECS[idx % len(ACCOUNT_VARIANT_SPECS)]
            copy_info = copy_map[account.account_id]
            header_title = copy_info["header_title"]
            caption = copy_info["caption"]
            hashtags = copy_info["hashtags"]

            job_id = f"{batch_id}-{account.account_id}"
            out_dir = self.settings.account_rendered_dir(account.account_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            header_png = out_dir / f"{job_id}_header.png"
            out_mp4 = out_dir / f"{job_id}.mp4"

            try:
                await asyncio.to_thread(render_tiktok_white_bubble_png, header_title, header_png)
                async with _get_render_lock():
                    out_duration = await asyncio.to_thread(
                        _render_variant_sync,
                        source_path=source_path,
                        header_png=header_png,
                        output_mp4=out_mp4,
                        spec=spec,
                    )
            finally:
                header_png.unlink(missing_ok=True)

            scheduled_utc = self._compute_next_slot(account, idx, reserved_utc)
            reserved_utc.append(scheduled_utc)

            # Use Direct Post if the account has video.publish scope, else Drafts/Inbox
            tok = self.storage.get_oauth_token(account.account_id)
            publish_target = (
                PublishTarget.DIRECT
                if (tok is not None and "video.publish" in tok.scope)
                else PublishTarget.DRAFT
            )

            plan_meta = {
                "mode": "auto_distributor",
                "source_label": source_label,
                "header_title": header_title,
                "speed": spec.speed,
                "speed_label": spec.label,
                "lighting_filter": spec.lighting_label,
                "duration_sec": round(out_duration, 2),
            }

            # Archive permanent altered copy + metadata into this account's dedicated Vault
            vault_dir = self.settings.account_vault_dir(account.account_id)
            vault_dir.mkdir(parents=True, exist_ok=True)
            vault_mp4 = vault_dir / f"{job_id}.mp4"
            vault_meta_path = vault_dir / f"{job_id}.json"
            shutil.copy2(out_mp4, vault_mp4)
            vault_meta = {
                "job_id": job_id,
                "chat_id": target_chat,
                "account_id": account.account_id,
                "account_name": account.display_name,
                "filename": vault_mp4.name,
                "title": display_title,
                "header_title": header_title,
                "caption": caption,
                "hashtags": hashtags,
                "speed": spec.speed,
                "speed_label": spec.label,
                "lighting_filter": spec.lighting_label,
                "duration_sec": round(out_duration, 2),
                "file_size_bytes": vault_mp4.stat().st_size if vault_mp4.exists() else 0,
                "scheduled_at": scheduled_utc.isoformat(),
                "source_label": source_label,
                "pushed_to_drafts": False,
                "created_at": utc_now().isoformat(),
            }
            vault_meta_path.write_text(json.dumps(vault_meta, indent=2), encoding="utf-8")
            plan_meta["vault_path"] = str(vault_mp4)

            job = VideoJob(
                job_id=job_id,
                batch_id=batch_id,
                chat_id=target_chat,
                user_id=target_user,
                account_id=account.account_id,
                source_video_path=str(source_path),
                rendered_video_path=str(vault_mp4),
                theme_id=spec.lighting_label,
                edit_plan_json=json.dumps(plan_meta),
                caption=caption,
                hashtags=hashtags,
                status=JobStatus.AWAITING_REVIEW,
                scheduled_at=scheduled_utc.isoformat(),
                publish_target=PublishTarget.DRAFT,
                edit_style="standard",
            )
            self.storage.save_job(job)
            created_jobs.append(job)

            summary_lines.append(
                f"<b>{idx + 1}. {html.escape(account.display_name)}</b> — Queued in Vault (auto-pushes to Drafts every 2 min)\n"
                f"   • Header: <code>{html.escape(header_title)}</code>\n"
                f"   • Variant: {html.escape(spec.label)} ({out_duration:.1f}s) · filter: <code>{html.escape(spec.lighting_label)}</code>\n"
                f"   • Caption: {html.escape(caption[:110])}\n"
                f"   • Tags: <code>{html.escape(' '.join(hashtags))}</code>"
            )

        if self.notify_callback and target_chat:
            msg = (
                f"<b>Auto-Scheduled to All {len(created_jobs)} TikTok Accounts!</b>\n"
                f"<i>Source: {html.escape(source_label)} · {html.escape(display_title)}</i>\n\n"
                + "\n\n".join(summary_lines)
            )
            try:
                await self.notify_callback(target_chat, msg)
            except Exception:
                logger.exception("Failed to send Telegram auto-schedule notification")

        return created_jobs
