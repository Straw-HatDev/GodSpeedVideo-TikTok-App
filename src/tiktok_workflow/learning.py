"""Self-learning feedback loop, analytics parsing, and per-account playbook memory."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from tiktok_workflow.config import AccountsConfig
from tiktok_workflow.models import (
    AccountPlaybook,
    EditFeedbackRecord,
    PostMetricsRecord,
    utc_now_iso,
)
from tiktok_workflow.storage import WorkflowStorage

logger = logging.getLogger(__name__)


def _parse_shorthand_number(raw: str) -> float:
    cleaned = raw.strip().lower().replace(",", "")
    mult = 1.0
    if cleaned.endswith("k"):
        mult = 1_000.0
        cleaned = cleaned[:-1]
    elif cleaned.endswith("m"):
        mult = 1_000_000.0
        cleaned = cleaned[:-1]
    return float(cleaned) * mult


def parse_performance_text(text: str) -> dict[str, Any]:
    """Parse flexible TikTok analytics text like 'views 12.5k likes 840 completion 41%'."""
    raw = text.strip()
    if not raw:
        raise ValueError("Please provide metrics such as 'views 12500 likes 840 completion 41%'.")

    result: dict[str, Any] = {
        "views": 0,
        "likes": 0,
        "comments": 0,
        "shares": 0,
        "avg_watch_sec": None,
        "completion_rate_pct": None,
        "notes": "",
    }
    matched_any = False

    int_patterns = {
        "views": r"(?:\bviews?\b\s*[:=]?\s*([\d.,]+[km]?)|([\d.,]+[km]?)\s*\bviews?\b)",
        "likes": r"(?:\blikes?\b\s*[:=]?\s*([\d.,]+[km]?)|([\d.,]+[km]?)\s*\blikes?\b)",
        "comments": r"(?:\b(?:comments?|cmts?)\b\s*[:=]?\s*([\d.,]+[km]?)|([\d.,]+[km]?)\s*\b(?:comments?|cmts?)\b)",
        "shares": r"(?:\bshares?\b\s*[:=]?\s*([\d.,]+[km]?)|([\d.,]+[km]?)\s*\bshares?\b)",
    }
    for key, pattern in int_patterns.items():
        m = re.search(pattern, raw, flags=re.IGNORECASE)
        if m:
            token = m.group(1) or m.group(2)
            result[key] = max(0, int(round(_parse_shorthand_number(token))))
            matched_any = True

    watch_m = re.search(
        r"(?:\b(?:avg\s*watch|watch(?:\s*time)?)\b\s*[:=]?\s*([\d.,]+)\s*(?:s|sec|secs)?|([\d.,]+)\s*(?:s|sec)\s*\bwatch\b)",
        raw,
        flags=re.IGNORECASE,
    )
    if watch_m:
        token = watch_m.group(1) or watch_m.group(2)
        result["avg_watch_sec"] = round(max(0.0, float(token.replace(",", ""))), 2)
        matched_any = True

    comp_m = re.search(
        r"(?:\b(?:completion(?:\s*rate)?|full\s*watch|watched\s*full)\b\s*[:=]?\s*([\d.,]+)\s*%?|([\d.,]+)\s*%\s*\b(?:completion|full\b))",
        raw,
        flags=re.IGNORECASE,
    )
    if comp_m:
        token = comp_m.group(1) or comp_m.group(2)
        result["completion_rate_pct"] = round(max(0.0, min(100.0, float(token.replace(",", "")))), 2)
        matched_any = True

    if not matched_any:
        raise ValueError(
            "Could not find metrics in that message. Try e.g. "
            "`views 12.5k likes 840 comments 35 shares 60 watch 14.2s completion 41%` "
            "or send a TikTok Analytics screenshot."
        )
    return result


class LearningEngine:
    """Tracks review feedback + post metrics and synthesizes per-account editing playbooks."""

    def __init__(
        self,
        *,
        storage: WorkflowStorage,
        accounts_config: AccountsConfig,
        api_key: str = "",
        reflection_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.storage = storage
        self.accounts_config = accounts_config
        self.api_key = api_key.strip()
        self.reflection_model = reflection_model

    async def record_feedback(
        self,
        *,
        job_id: str,
        account_id: str,
        signal_type: str,
        rating: int | None = None,
        note: str = "",
        before_value: str = "",
        after_value: str = "",
        theme_id: str = "",
        use_ai_reflection: bool = False,
    ) -> EditFeedbackRecord:
        record = EditFeedbackRecord(
            feedback_id=uuid.uuid4().hex[:12],
            job_id=job_id,
            account_id=account_id,
            signal_type=signal_type,
            rating=rating,
            note=note.strip(),
            before_value=before_value.strip(),
            after_value=after_value.strip(),
            theme_id=theme_id,
        )
        self.storage.save_feedback(record)
        await self.refresh_playbook(account_id, use_ai_reflection=use_ai_reflection)
        return record

    async def record_metrics(
        self,
        *,
        job_id: str,
        account_id: str,
        views: int = 0,
        likes: int = 0,
        comments: int = 0,
        shares: int = 0,
        avg_watch_sec: float | None = None,
        completion_rate_pct: float | None = None,
        source: str = "manual",
        notes: str = "",
        use_ai_reflection: bool = False,
    ) -> PostMetricsRecord:
        record = PostMetricsRecord(
            metric_id=uuid.uuid4().hex[:12],
            job_id=job_id,
            account_id=account_id,
            views=max(0, int(views)),
            likes=max(0, int(likes)),
            comments=max(0, int(comments)),
            shares=max(0, int(shares)),
            avg_watch_sec=avg_watch_sec,
            completion_rate_pct=completion_rate_pct,
            source=source,
            notes=notes.strip(),
        )
        self.storage.save_post_metrics(record)
        await self.refresh_playbook(account_id, use_ai_reflection=use_ai_reflection)
        return record

    async def refresh_playbook(
        self,
        account_id: str,
        *,
        use_ai_reflection: bool = False,
    ) -> AccountPlaybook:
        feedback_list = self.storage.list_feedback(account_id, limit=40)
        metrics_list = self.storage.list_post_metrics(account_id=account_id, limit=30)
        recent_jobs = self.storage.list_recent_jobs(account_id=account_id, limit=30)
        jobs_by_id = {j.job_id: j for j in recent_jobs}

        rules_lines: list[str] = []
        avoid_patterns: list[str] = []
        winning_examples: list[str] = []

        # 1. Explicit creator notes (highest signal priority).
        notes = [f.note for f in feedback_list if f.signal_type == "note" and f.note]
        for note_text in notes[:6]:
            rules_lines.append(f"- Creator feedback: {note_text}")

        # 2. Theme preference scoring across review signals and post analytics.
        theme_scores: dict[str, int] = defaultdict(int)
        for fb in feedback_list:
            if fb.signal_type == "rated_up" and fb.theme_id:
                theme_scores[fb.theme_id] += 2
            elif fb.signal_type == "approved" and fb.theme_id:
                theme_scores[fb.theme_id] += 1
            elif fb.signal_type == "cancelled" and fb.theme_id:
                theme_scores[fb.theme_id] -= 1
            elif fb.signal_type == "note" and fb.theme_id:
                theme_scores[fb.theme_id] -= 1
            elif fb.signal_type == "theme_changed":
                if fb.after_value:
                    theme_scores[fb.after_value] += 2
                if fb.before_value:
                    theme_scores[fb.before_value] -= 1
                    avoid_patterns.append(f"Creator swapped away from theme '{fb.before_value}'")

        for m in metrics_list:
            job = jobs_by_id.get(m.job_id) or self.storage.get_job(m.job_id)
            if job is not None and job.theme_id:
                if m.views >= 1000 or (m.completion_rate_pct is not None and m.completion_rate_pct >= 30.0):
                    theme_scores[job.theme_id] += 2

        preferred_themes = [tid for tid, sc in sorted(theme_scores.items(), key=lambda x: -x[1]) if sc > 0]
        disfavored_themes = [tid for tid, sc in sorted(theme_scores.items(), key=lambda x: x[1]) if sc < 0]
        if preferred_themes:
            rules_lines.append(f"- Preferred visual themes (proven high approval/views): {', '.join(preferred_themes[:3])}")
        if disfavored_themes:
            rules_lines.append(f"- Avoid/use sparingly themes: {', '.join(disfavored_themes[:3])}")
            for tid in disfavored_themes[:3]:
                avoid_patterns.append(f"Low score for theme '{tid}'")

        # 3. Caption rewrite preferences & top approved examples.
        caption_rewrites = [
            (fb.before_value, fb.after_value)
            for fb in feedback_list
            if fb.signal_type == "caption_edited" and fb.after_value
        ]
        for before_cap, after_cap in caption_rewrites[:3]:
            short_after = after_cap.replace("\n", " ")[:140]
            winning_examples.append(short_after)
            if before_cap:
                short_before = before_cap.replace("\n", " ")[:90]
                rules_lines.append(
                    f"- Creator rewrote caption style from '{short_before}' -> '{short_after}'"
                )

        # 4. Performance-backed winners (Level 2) + Explore/Exploit guidance.
        if metrics_list:
            ranked = sorted(
                metrics_list,
                key=lambda m: (m.completion_rate_pct or 0.0, m.views, m.likes),
                reverse=True,
            )
            top = ranked[0]
            top_job = jobs_by_id.get(top.job_id) or self.storage.get_job(top.job_id)
            comp_str = f", {top.completion_rate_pct:.1f}% completion" if top.completion_rate_pct is not None else ""
            watch_str = f", {top.avg_watch_sec:.1f}s avg watch" if top.avg_watch_sec is not None else ""
            if top_job is not None:
                rules_lines.append(
                    f"- Top-performing post ({top.views} views, {top.likes} likes{watch_str}{comp_str}) "
                    f"used theme '{top_job.theme_id}' and caption '{top_job.caption[:90]}'"
                )
                winning_examples.append(
                    f"[{top_job.theme_id} | {top.views} views] {top_job.caption[:110]}"
                )
            rules_lines.append(
                "- Explore/Exploit balance: repeat proven winning pacing & style ~80% of the time, "
                "and test 1 controlled fresh hook/framing/theme variation ~20% of the time."
            )

        # Fallback approved caption examples if none yet.
        if len(winning_examples) < 3:
            for fb in feedback_list:
                if fb.signal_type in ("rated_up", "approved"):
                    job = jobs_by_id.get(fb.job_id) or self.storage.get_job(fb.job_id)
                    if job is not None and job.caption:
                        ex = f"[{job.theme_id}] {job.caption[:110]}"
                        if ex not in winning_examples:
                            winning_examples.append(ex)
                    if len(winning_examples) >= 4:
                        break

        rules_text = "\n".join(rules_lines) if rules_lines else ""

        if use_ai_reflection and self.api_key and (feedback_list or metrics_list):
            try:
                refined = await asyncio.to_thread(
                    self._reflect_rules_sync,
                    account_id=account_id,
                    draft_rules=rules_text,
                    notes=notes[:6],
                    winning_examples=winning_examples[:4],
                )
                if refined.strip():
                    rules_text = refined.strip()
            except Exception:
                logger.warning("Playbook AI reflection failed for %s; using deterministic rules", account_id, exc_info=True)

        playbook = AccountPlaybook(
            account_id=account_id,
            rules_markdown=rules_text,
            winning_examples_json=json.dumps(winning_examples[:5]),
            avoid_patterns_json=json.dumps(list(dict.fromkeys(avoid_patterns))[:6]),
            feedback_count=len(feedback_list) + len(metrics_list),
            updated_at=utc_now_iso(),
        )
        self.storage.save_playbook(playbook)
        return playbook

    def _reflect_rules_sync(
        self,
        *,
        account_id: str,
        draft_rules: str,
        notes: list[str],
        winning_examples: list[str],
    ) -> str:
        from google import genai

        profile = self.accounts_config.get(account_id)
        client = genai.Client(api_key=self.api_key)
        prompt = (
            f"Distill the editing & copy preferences for TikTok account '{profile.display_name}' "
            "into 4 to 7 crisp, actionable bullet points for an AI video editor.\n"
            "Keep concrete theme names, pacing instructions, hook/caption preferences, and explore/exploit tips.\n\n"
            f"Empirical signals:\n{draft_rules}\n\n"
            f"Creator notes: {notes}\n"
            f"Winning examples: {winning_examples}\n"
        )
        resp = client.models.generate_content(model=self.reflection_model, contents=prompt)
        return (resp.text or "").strip()

    def build_prompt_context(self, account_id: str) -> str:
        """Return formatted learned account memory for prompt injection, or '' if empty."""
        playbook = self.storage.get_playbook(account_id)
        if playbook is None or not playbook.rules_markdown.strip():
            return ""

        examples = json.loads(playbook.winning_examples_json or "[]")
        avoid = json.loads(playbook.avoid_patterns_json or "[]")
        lines = [
            f"<LEARNED_ACCOUNT_MEMORY signals=\"{playbook.feedback_count}\">",
            playbook.rules_markdown.strip(),
        ]
        if examples:
            lines.append("Winning past examples:")
            for ex in examples[:4]:
                lines.append(f"  * {ex}")
        if avoid:
            lines.append("Avoid repeating:")
            for av in avoid[:4]:
                lines.append(f"  * {av}")
        lines.append("</LEARNED_ACCOUNT_MEMORY>")
        return "\n".join(lines)

    def format_playbook_summary(self, account_id: str) -> str:
        """Format a readable /brain summary for Telegram."""
        profile = self.accounts_config.get(account_id)
        playbook = self.storage.get_playbook(account_id)
        if playbook is None or not playbook.rules_markdown.strip():
            return f"• {profile.short_label}: No feedback or performance logs yet."
        return (
            f"• {profile.short_label} ({playbook.feedback_count} signals learned):\n"
            f"{playbook.rules_markdown.strip()}"
        )

    async def extract_metrics_from_screenshot(self, image_path: Path) -> dict[str, Any]:
        """Use Gemini multimodal vision to extract TikTok Analytics metrics from a screenshot."""
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required to read analytics screenshots.")
        return await asyncio.to_thread(self._extract_metrics_sync, image_path)

    def _extract_metrics_sync(self, image_path: Path) -> dict[str, Any]:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class _MetricsSchema(BaseModel):
            views: int = Field(default=0, description="Total video views.")
            likes: int = Field(default=0, description="Total likes.")
            comments: int = Field(default=0, description="Total comments.")
            shares: int = Field(default=0, description="Total shares.")
            avg_watch_sec: float | None = Field(
                default=None, description="Average watch time in seconds if shown."
            )
            completion_rate_pct: float | None = Field(
                default=None, description="Watched full video percentage (0-100) if shown."
            )
            summary_note: str = Field(
                default="", description="Brief 1-sentence retention takeaway from the chart/retention graph."
            )

        suffix = image_path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        img_bytes = image_path.read_bytes()

        client = genai.Client(api_key=self.api_key)
        prompt = (
            "Extract the TikTok Analytics performance metrics from this screenshot accurately. "
            "Convert shorthand like 12.5K to 12500. Return null for avg_watch_sec or completion_rate_pct if not visible."
        )
        part = types.Part.from_bytes(data=img_bytes, mime_type=mime)
        resp = client.models.generate_content(
            model=self.reflection_model,
            contents=[prompt, part],
            config={
                "response_mime_type": "application/json",
                "response_schema": _MetricsSchema,
            },
        )
        data = (
            resp.parsed.model_dump()
            if getattr(resp, "parsed", None) is not None
            else json.loads(resp.text)
        )
        return {
            "views": max(0, int(data.get("views") or 0)),
            "likes": max(0, int(data.get("likes") or 0)),
            "comments": max(0, int(data.get("comments") or 0)),
            "shares": max(0, int(data.get("shares") or 0)),
            "avg_watch_sec": data.get("avg_watch_sec"),
            "completion_rate_pct": data.get("completion_rate_pct"),
            "notes": str(data.get("summary_note") or ""),
        }
