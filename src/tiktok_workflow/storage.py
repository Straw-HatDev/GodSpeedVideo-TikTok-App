"""SQLite persistence layer for OAuth tokens, video jobs, and Telegram sessions."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from tiktok_workflow.models import (
    AccountPlaybook,
    EditFeedbackRecord,
    JobStatus,
    OAuthTokenRecord,
    PostMetricsRecord,
    PublishTarget,
    SessionStep,
    TelegramSession,
    VideoJob,
    utc_now_iso,
)


class WorkflowStorage:
    """Thread-safe SQLite store with WAL mode and atomic token rotation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._create_tables()

    def _create_tables(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS oauth_tokens (
                    account_id TEXT PRIMARY KEY,
                    open_id TEXT NOT NULL,
                    access_token TEXT NOT NULL,
                    refresh_token TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    refresh_expires_at TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS oauth_states (
                    state TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS upload_tokens (
                    token TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS video_jobs (
                    job_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    account_id TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    rendered_video_path TEXT NOT NULL,
                    theme_id TEXT NOT NULL,
                    edit_plan_json TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    hashtags_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    scheduled_at TEXT NOT NULL,
                    publish_id TEXT,
                    error_message TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    music_path TEXT,
                    publish_target TEXT NOT NULL DEFAULT 'draft',
                    edit_style TEXT NOT NULL DEFAULT 'standard',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_video_jobs_status_sched
                ON video_jobs (status, scheduled_at);

                CREATE INDEX IF NOT EXISTS idx_video_jobs_batch
                ON video_jobs (batch_id);

                CREATE TABLE IF NOT EXISTS telegram_sessions (
                    session_id TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    source_video_path TEXT NOT NULL,
                    video_duration_sec REAL NOT NULL,
                    target_selection TEXT NOT NULL,
                    edit_style TEXT NOT NULL DEFAULT 'standard',
                    selected_theme_override TEXT,
                    selected_music_path TEXT,
                    scheduled_at_iso TEXT,
                    publish_target TEXT NOT NULL DEFAULT 'draft',
                    state TEXT NOT NULL,
                    active_job_ids_json TEXT NOT NULL,
                    editing_job_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_telegram_sessions_chat
                ON telegram_sessions (chat_id, updated_at);

                CREATE TABLE IF NOT EXISTS edit_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    signal_type TEXT NOT NULL,
                    rating INTEGER,
                    note TEXT NOT NULL,
                    before_value TEXT NOT NULL,
                    after_value TEXT NOT NULL,
                    theme_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_edit_feedback_account
                ON edit_feedback (account_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS account_playbooks (
                    account_id TEXT PRIMARY KEY,
                    rules_markdown TEXT NOT NULL,
                    winning_examples_json TEXT NOT NULL,
                    avoid_patterns_json TEXT NOT NULL,
                    feedback_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS post_metrics (
                    metric_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    views INTEGER NOT NULL DEFAULT 0,
                    likes INTEGER NOT NULL DEFAULT 0,
                    comments INTEGER NOT NULL DEFAULT 0,
                    shares INTEGER NOT NULL DEFAULT 0,
                    avg_watch_sec REAL,
                    completion_rate_pct REAL,
                    source TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_post_metrics_account
                ON post_metrics (account_id, recorded_at DESC);

                CREATE INDEX IF NOT EXISTS idx_post_metrics_job
                ON post_metrics (job_id, recorded_at DESC);
                """
            )
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        job_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(video_jobs)").fetchall()
        }
        if "music_path" not in job_cols:
            self._conn.execute("ALTER TABLE video_jobs ADD COLUMN music_path TEXT")
        if "publish_target" not in job_cols:
            self._conn.execute(
                "ALTER TABLE video_jobs ADD COLUMN publish_target TEXT NOT NULL DEFAULT 'draft'"
            )
        if "edit_style" not in job_cols:
            self._conn.execute(
                "ALTER TABLE video_jobs ADD COLUMN edit_style TEXT NOT NULL DEFAULT 'standard'"
            )

        session_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(telegram_sessions)").fetchall()
        }
        if "selected_music_path" not in session_cols:
            self._conn.execute(
                "ALTER TABLE telegram_sessions ADD COLUMN selected_music_path TEXT"
            )
        if "publish_target" not in session_cols:
            self._conn.execute(
                "ALTER TABLE telegram_sessions ADD COLUMN publish_target TEXT NOT NULL DEFAULT 'draft'"
            )
        if "edit_style" not in session_cols:
            self._conn.execute(
                "ALTER TABLE telegram_sessions ADD COLUMN edit_style TEXT NOT NULL DEFAULT 'standard'"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # OAuth states & TikTok tokens
    # ------------------------------------------------------------------

    def save_oauth_state(self, state: str, account_id: str, expires_at: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO oauth_states (state, account_id, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT(state) DO UPDATE SET
                    account_id=excluded.account_id,
                    expires_at=excluded.expires_at
                """,
                (state, account_id, expires_at),
            )

    def consume_oauth_state(self, state: str, now_iso: str | None = None) -> str | None:
        """Pop and validate an OAuth CSRF state, returning the bound account_id if valid."""
        now_val = now_iso or utc_now_iso()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT account_id, expires_at FROM oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
            self._conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
            if row is None or str(row["expires_at"]) < now_val:
                return None
            return str(row["account_id"])

    def save_upload_token(
        self,
        token: str,
        chat_id: int,
        user_id: int,
        expires_at: str,
        *,
        now_iso: str | None = None,
    ) -> None:
        """Persist a short-lived private web-upload token bound to a Telegram chat and user."""
        now_val = now_iso or utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM upload_tokens WHERE expires_at < ?", (now_val,))
            self._conn.execute(
                """
                INSERT INTO upload_tokens (token, chat_id, user_id, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(token) DO UPDATE SET
                    chat_id=excluded.chat_id,
                    user_id=excluded.user_id,
                    expires_at=excluded.expires_at
                """,
                (token, int(chat_id), int(user_id), expires_at),
            )

    def get_upload_token(
        self,
        token: str,
        now_iso: str | None = None,
    ) -> tuple[int, int] | None:
        """Validate an upload token non-destructively, returning (chat_id, user_id) if active."""
        now_val = now_iso or utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT chat_id, user_id, expires_at FROM upload_tokens WHERE token = ?",
                (token,),
            ).fetchone()
            if row is None or str(row["expires_at"]) < now_val:
                return None
            return (int(row["chat_id"]), int(row["user_id"]))

    def consume_upload_token(
        self,
        token: str,
        now_iso: str | None = None,
    ) -> tuple[int, int] | None:
        """Atomically consume an upload token once, returning (chat_id, user_id) if valid."""
        now_val = now_iso or utc_now_iso()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT chat_id, user_id, expires_at FROM upload_tokens WHERE token = ?",
                (token,),
            ).fetchone()
            self._conn.execute("DELETE FROM upload_tokens WHERE token = ?", (token,))
            if row is None or str(row["expires_at"]) < now_val:
                return None
            return (int(row["chat_id"]), int(row["user_id"]))

    def save_oauth_token(self, token: OAuthTokenRecord) -> None:
        """Insert or atomically replace an account's TikTok OAuth tokens (handles rotation)."""
        now_val = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO oauth_tokens (
                    account_id, open_id, access_token, refresh_token,
                    expires_at, refresh_expires_at, scope, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    open_id=excluded.open_id,
                    access_token=excluded.access_token,
                    refresh_token=excluded.refresh_token,
                    expires_at=excluded.expires_at,
                    refresh_expires_at=excluded.refresh_expires_at,
                    scope=excluded.scope,
                    updated_at=excluded.updated_at
                """,
                (
                    token.account_id,
                    token.open_id,
                    token.access_token,
                    token.refresh_token,
                    token.expires_at,
                    token.refresh_expires_at,
                    token.scope,
                    now_val,
                ),
            )

    def get_oauth_token(self, account_id: str) -> OAuthTokenRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM oauth_tokens WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        return OAuthTokenRecord(
            account_id=str(row["account_id"]),
            open_id=str(row["open_id"]),
            access_token=str(row["access_token"]),
            refresh_token=str(row["refresh_token"]),
            expires_at=str(row["expires_at"]),
            refresh_expires_at=str(row["refresh_expires_at"]),
            scope=str(row["scope"]),
            updated_at=str(row["updated_at"]),
        )

    def list_connected_accounts(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT account_id FROM oauth_tokens ORDER BY account_id"
            ).fetchall()
        return [str(r["account_id"]) for r in rows]

    # ------------------------------------------------------------------
    # Video jobs
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_utc_iso(ts: str) -> str:
        parsed = datetime.fromisoformat(ts)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> VideoJob:
        keys = set(row.keys())
        return VideoJob(
            job_id=str(row["job_id"]),
            batch_id=str(row["batch_id"]),
            chat_id=int(row["chat_id"]),
            user_id=int(row["user_id"]),
            account_id=str(row["account_id"]),
            source_video_path=str(row["source_video_path"]),
            rendered_video_path=str(row["rendered_video_path"]),
            theme_id=str(row["theme_id"]),
            edit_plan_json=str(row["edit_plan_json"]),
            caption=str(row["caption"]),
            hashtags=[str(t) for t in json.loads(row["hashtags_json"])],
            status=JobStatus(str(row["status"])),
            scheduled_at=str(row["scheduled_at"]),
            publish_id=row["publish_id"],
            error_message=row["error_message"],
            retry_count=int(row["retry_count"]),
            music_path=row["music_path"],
            publish_target=PublishTarget(str(row["publish_target"] or "draft")),
            edit_style=str(row["edit_style"] or "standard") if "edit_style" in keys else "standard",
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def save_job(self, job: VideoJob) -> VideoJob:
        job.scheduled_at = self._normalize_utc_iso(job.scheduled_at)
        job.updated_at = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO video_jobs (
                    job_id, batch_id, chat_id, user_id, account_id,
                    source_video_path, rendered_video_path, theme_id,
                    edit_plan_json, caption, hashtags_json, status,
                    scheduled_at, publish_id, error_message, retry_count,
                    music_path, publish_target, edit_style, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    rendered_video_path=excluded.rendered_video_path,
                    theme_id=excluded.theme_id,
                    edit_plan_json=excluded.edit_plan_json,
                    caption=excluded.caption,
                    hashtags_json=excluded.hashtags_json,
                    status=excluded.status,
                    scheduled_at=excluded.scheduled_at,
                    publish_id=excluded.publish_id,
                    error_message=excluded.error_message,
                    retry_count=excluded.retry_count,
                    music_path=excluded.music_path,
                    publish_target=excluded.publish_target,
                    edit_style=excluded.edit_style,
                    updated_at=excluded.updated_at
                """,
                (
                    job.job_id,
                    job.batch_id,
                    job.chat_id,
                    job.user_id,
                    job.account_id,
                    job.source_video_path,
                    job.rendered_video_path,
                    job.theme_id,
                    job.edit_plan_json,
                    job.caption,
                    json.dumps(job.hashtags),
                    job.status.value,
                    job.scheduled_at,
                    job.publish_id,
                    job.error_message,
                    job.retry_count,
                    job.music_path,
                    job.publish_target.value,
                    job.edit_style,
                    job.created_at,
                    job.updated_at,
                ),
            )
        return job

    def get_job(self, job_id: str) -> VideoJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM video_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs_by_batch(self, batch_id: str) -> list[VideoJob]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM video_jobs WHERE batch_id = ? ORDER BY created_at ASC",
                (batch_id,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def list_jobs(
        self,
        *,
        chat_id: int | None = None,
        status: JobStatus | None = None,
        limit: int = 50,
    ) -> list[VideoJob]:
        clauses: list[str] = []
        params: list[object] = []
        if chat_id is not None:
            clauses.append("chat_id = ?")
            params.append(chat_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM video_jobs {where} ORDER BY scheduled_at ASC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_due_jobs(self, now_iso: str | None = None) -> list[VideoJob]:
        """Return approved jobs whose scheduled_at <= now_iso (ISO-8601 UTC)."""
        cutoff_str = now_iso or utc_now_iso()
        cutoff_dt = datetime.fromisoformat(cutoff_str)
        if cutoff_dt.tzinfo is None:
            cutoff_dt = cutoff_dt.replace(tzinfo=timezone.utc)
        cutoff_dt = cutoff_dt.astimezone(timezone.utc)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM video_jobs
                WHERE status = ?
                ORDER BY scheduled_at ASC
                """,
                (JobStatus.APPROVED.value,),
            ).fetchall()

        due: list[VideoJob] = []
        for row in rows:
            job = self._row_to_job(row)
            sched_dt = datetime.fromisoformat(job.scheduled_at)
            if sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=timezone.utc)
            if sched_dt.astimezone(timezone.utc) <= cutoff_dt:
                due.append(job)
        due.sort(key=lambda j: datetime.fromisoformat(j.scheduled_at).astimezone(timezone.utc))
        return due

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        publish_id: str | None = None,
        error_message: str | None = None,
        increment_retry: bool = False,
    ) -> VideoJob | None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM video_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            retry_count = int(row["retry_count"]) + (1 if increment_retry else 0)
            now_val = utc_now_iso()
            self._conn.execute(
                """
                UPDATE video_jobs
                SET status = ?,
                    publish_id = COALESCE(?, publish_id),
                    error_message = ?,
                    retry_count = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (status.value, publish_id, error_message, retry_count, now_val, job_id),
            )
        return self.get_job(job_id)

    def reclaim_stale_uploading_jobs(self) -> int:
        """Reset any jobs interrupted mid-upload back to APPROVED so the scheduler retries them."""
        now_val = utc_now_iso()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                UPDATE video_jobs
                SET status = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE status = ?
                """,
                (
                    JobStatus.APPROVED.value,
                    "Recovered after restart during upload",
                    now_val,
                    JobStatus.UPLOADING.value,
                ),
            )
            return int(cursor.rowcount)

    def has_active_jobs_for_source(self, source_video_path: str) -> bool:
        """Return True if any non-terminal job still needs source_video_path."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM video_jobs
                WHERE source_video_path = ? AND status IN (?, ?, ?)
                LIMIT 1
                """,
                (
                    source_video_path,
                    JobStatus.AWAITING_REVIEW.value,
                    JobStatus.APPROVED.value,
                    JobStatus.UPLOADING.value,
                ),
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Telegram sessions
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> TelegramSession:
        keys = set(row.keys())
        raw_state = str(row["state"])
        try:
            state = SessionStep(raw_state)
        except ValueError:
            state = SessionStep.COMPLETED
        return TelegramSession(
            session_id=str(row["session_id"]),
            chat_id=int(row["chat_id"]),
            user_id=int(row["user_id"]),
            source_video_path=str(row["source_video_path"]),
            video_duration_sec=float(row["video_duration_sec"]),
            target_selection=str(row["target_selection"]),
            edit_style=str(row["edit_style"] or "standard") if "edit_style" in keys else "standard",
            selected_theme_override=row["selected_theme_override"],
            selected_music_path=row["selected_music_path"],
            scheduled_at_iso=row["scheduled_at_iso"],
            publish_target=PublishTarget(str(row["publish_target"] or "draft")),
            state=state,
            active_job_ids=[str(j) for j in json.loads(row["active_job_ids_json"])],
            editing_job_id=row["editing_job_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def save_session(self, session: TelegramSession) -> TelegramSession:
        session.updated_at = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO telegram_sessions (
                    session_id, chat_id, user_id, source_video_path,
                    video_duration_sec, target_selection, edit_style,
                    selected_theme_override, selected_music_path,
                    scheduled_at_iso, publish_target, state,
                    active_job_ids_json, editing_job_id,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    target_selection=excluded.target_selection,
                    edit_style=excluded.edit_style,
                    selected_theme_override=excluded.selected_theme_override,
                    selected_music_path=excluded.selected_music_path,
                    scheduled_at_iso=excluded.scheduled_at_iso,
                    publish_target=excluded.publish_target,
                    state=excluded.state,
                    active_job_ids_json=excluded.active_job_ids_json,
                    editing_job_id=excluded.editing_job_id,
                    updated_at=excluded.updated_at
                """,
                (
                    session.session_id,
                    session.chat_id,
                    session.user_id,
                    session.source_video_path,
                    session.video_duration_sec,
                    session.target_selection,
                    session.edit_style,
                    session.selected_theme_override,
                    session.selected_music_path,
                    session.scheduled_at_iso,
                    session.publish_target.value,
                    session.state.value,
                    json.dumps(session.active_job_ids),
                    session.editing_job_id,
                    session.created_at,
                    session.updated_at,
                ),
            )
        return session

    def get_session(self, session_id: str) -> TelegramSession | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM telegram_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def get_latest_session_for_chat(self, chat_id: int) -> TelegramSession | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM telegram_sessions
                WHERE chat_id = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (chat_id,),
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM telegram_sessions WHERE session_id = ?",
                (session_id,),
            )

    def list_recent_jobs(
        self,
        *,
        chat_id: int | None = None,
        account_id: str | None = None,
        limit: int = 10,
    ) -> list[VideoJob]:
        clauses: list[str] = []
        params: list[object] = []
        if chat_id is not None:
            clauses.append("chat_id = ?")
            params.append(chat_id)
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM video_jobs {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_job(r) for r in rows]

    # ------------------------------------------------------------------
    # Feedback, Playbooks & Post Metrics (Self-Learning)
    # ------------------------------------------------------------------

    def save_feedback(self, record: EditFeedbackRecord) -> EditFeedbackRecord:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO edit_feedback (
                    feedback_id, job_id, account_id, signal_type, rating,
                    note, before_value, after_value, theme_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.feedback_id,
                    record.job_id,
                    record.account_id,
                    record.signal_type,
                    record.rating,
                    record.note,
                    record.before_value,
                    record.after_value,
                    record.theme_id,
                    record.created_at,
                ),
            )
        return record

    def list_feedback(self, account_id: str, limit: int = 30) -> list[EditFeedbackRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM edit_feedback
                WHERE account_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (account_id, limit),
            ).fetchall()
        return [
            EditFeedbackRecord(
                feedback_id=str(r["feedback_id"]),
                job_id=str(r["job_id"]),
                account_id=str(r["account_id"]),
                signal_type=str(r["signal_type"]),
                rating=int(r["rating"]) if r["rating"] is not None else None,
                note=str(r["note"]),
                before_value=str(r["before_value"]),
                after_value=str(r["after_value"]),
                theme_id=str(r["theme_id"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def save_playbook(self, playbook: AccountPlaybook) -> AccountPlaybook:
        playbook.updated_at = utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO account_playbooks (
                    account_id, rules_markdown, winning_examples_json,
                    avoid_patterns_json, feedback_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    rules_markdown=excluded.rules_markdown,
                    winning_examples_json=excluded.winning_examples_json,
                    avoid_patterns_json=excluded.avoid_patterns_json,
                    feedback_count=excluded.feedback_count,
                    updated_at=excluded.updated_at
                """,
                (
                    playbook.account_id,
                    playbook.rules_markdown,
                    playbook.winning_examples_json,
                    playbook.avoid_patterns_json,
                    playbook.feedback_count,
                    playbook.updated_at,
                ),
            )
        return playbook

    def get_playbook(self, account_id: str) -> AccountPlaybook | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM account_playbooks WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        return AccountPlaybook(
            account_id=str(row["account_id"]),
            rules_markdown=str(row["rules_markdown"]),
            winning_examples_json=str(row["winning_examples_json"]),
            avoid_patterns_json=str(row["avoid_patterns_json"]),
            feedback_count=int(row["feedback_count"]),
            updated_at=str(row["updated_at"]),
        )

    def save_post_metrics(self, record: PostMetricsRecord) -> PostMetricsRecord:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO post_metrics (
                    metric_id, job_id, account_id, views, likes, comments,
                    shares, avg_watch_sec, completion_rate_pct, source, notes, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.metric_id,
                    record.job_id,
                    record.account_id,
                    record.views,
                    record.likes,
                    record.comments,
                    record.shares,
                    record.avg_watch_sec,
                    record.completion_rate_pct,
                    record.source,
                    record.notes,
                    record.recorded_at,
                ),
            )
        return record

    def list_post_metrics(
        self,
        *,
        account_id: str | None = None,
        job_id: str | None = None,
        limit: int = 30,
    ) -> list[PostMetricsRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if job_id is not None:
            clauses.append("job_id = ?")
            params.append(job_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM post_metrics {where} ORDER BY recorded_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [
            PostMetricsRecord(
                metric_id=str(r["metric_id"]),
                job_id=str(r["job_id"]),
                account_id=str(r["account_id"]),
                views=int(r["views"]),
                likes=int(r["likes"]),
                comments=int(r["comments"]),
                shares=int(r["shares"]),
                avg_watch_sec=float(r["avg_watch_sec"]) if r["avg_watch_sec"] is not None else None,
                completion_rate_pct=(
                    float(r["completion_rate_pct"]) if r["completion_rate_pct"] is not None else None
                ),
                source=str(r["source"]),
                notes=str(r["notes"]),
                recorded_at=str(r["recorded_at"]),
            )
            for r in rows
        ]
