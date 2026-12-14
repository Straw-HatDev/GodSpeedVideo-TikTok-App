"""Unified 24/7 cloud entrypoint running FastAPI OAuth server, Telegram bot, and scheduler."""

from __future__ import annotations

import asyncio
import logging
import signal

from tiktok_workflow.agents import AgentOrchestrator, build_ai_provider
from tiktok_workflow.auto_distributor import AutoDistributor
from tiktok_workflow.config import AppSettings, load_settings
from tiktok_workflow.learning import LearningEngine
from tiktok_workflow.music import MusicLibrary
from tiktok_workflow.scheduler import DraftScheduler
from tiktok_workflow.storage import WorkflowStorage
from tiktok_workflow.telegram_bot import TelegramWorkflowBot
from tiktok_workflow.telegram_menus import MenuEngine
from tiktok_workflow.tiktok_client import TikTokClient
from tiktok_workflow.web import create_web_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def run_cloud_app(settings: AppSettings | None = None) -> None:
    """Boot the web server, Telegram bot polling, and 24/7 Drafts scheduler."""
    cfg = settings or load_settings()
    if cfg.accounts_config is None:
        raise FileNotFoundError(
            f"Accounts config not found at {cfg.accounts_config_path}. "
            "Set ACCOUNTS_CONFIG_PATH or provide config/accounts.json."
        )
    cfg.ensure_directories()

    storage = WorkflowStorage(cfg.db_path)
    reclaimed = storage.reclaim_stale_uploading_jobs()
    if reclaimed > 0:
        logger.warning("Reclaimed %d interrupted uploading job(s) back to approved.", reclaimed)

    if cfg.ai_provider == "gemini" and not cfg.gemini_api_key:
        logger.warning(
            "AI_PROVIDER=gemini but GEMINI_API_KEY is empty; falling back to RuleBasedAIProvider."
        )

    ai_provider = build_ai_provider(
        cfg.ai_provider,
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
        enable_critic=cfg.enable_critic_pass,
    )
    learning_engine = LearningEngine(
        storage=storage,
        accounts_config=cfg.accounts_config,
        api_key=cfg.gemini_api_key,
    )
    orchestrator = AgentOrchestrator(
        accounts_config=cfg.accounts_config,
        ai_provider=ai_provider,
        storage=storage,
        rendered_dir=cfg.rendered_dir,
        learning_engine=learning_engine,
    )
    tiktok_client = TikTokClient(
        client_key=cfg.tiktok_client_key,
        client_secret=cfg.tiktok_client_secret,
        redirect_uri=cfg.tiktok_redirect_uri,
        storage=storage,
        oauth_scope=cfg.tiktok_oauth_scope,
    )
    music_library = MusicLibrary(cfg.music_dir)
    menu_engine = MenuEngine(
        storage=storage,
        accounts_config=cfg.accounts_config,
        orchestrator=orchestrator,
        timezone_name=cfg.default_timezone,
        learning_engine=learning_engine,
        music_library=music_library,
        public_base_url=cfg.public_base_url,
    )
    bot = TelegramWorkflowBot(
        settings=cfg,
        storage=storage,
        menu_engine=menu_engine,
        learning_engine=learning_engine,
    )
    auto_distributor = AutoDistributor(
        settings=cfg,
        storage=storage,
        accounts_config=cfg.accounts_config,
        notify_callback=bot.send_notification if cfg.telegram_bot_token else None,
    )
    bot.auto_distributor = auto_distributor
    default_chat_id = min(cfg.telegram_allowed_user_ids) if cfg.telegram_allowed_user_ids else 0
    scheduler = DraftScheduler(
        storage=storage,
        accounts_config=cfg.accounts_config,
        tiktok_client=tiktok_client,
        notify_callback=bot.send_notification if cfg.telegram_bot_token else None,
        poll_interval_seconds=cfg.scheduler_poll_seconds,
        max_retries=cfg.max_job_retries,
        learning_engine=learning_engine,
        preferred_privacy=cfg.tiktok_privacy_level,
        public_base_url=cfg.public_base_url,
        vault_dir=cfg.vault_dir,
        vault_push_interval_seconds=120,
        default_chat_id=default_chat_id,
    )
    bot.scheduler = scheduler
    web_app = create_web_app(
        storage=storage,
        accounts_config=cfg.accounts_config,
        tiktok_client=tiktok_client,
        raw_uploads_dir=cfg.raw_uploads_dir,
        vault_dir=cfg.vault_dir,
        menu_engine=menu_engine,
        send_menu_callback=bot.send_menu if cfg.telegram_bot_token else None,
        auto_distributor=auto_distributor,
    )

    import uvicorn

    uv_config = uvicorn.Config(
        web_app,
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )
    server = uvicorn.Server(uv_config)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                pass

    if cfg.telegram_bot_token:
        await bot.start_polling()
        logger.info("Telegram bot polling started.")
    else:
        logger.warning("TELEGRAM_BOT_TOKEN not set; Telegram bot polling is disabled.")

    scheduler_task = asyncio.create_task(scheduler.run_forever(stop_event))
    server_task = asyncio.create_task(server.serve())
    stop_wait_task = asyncio.create_task(stop_event.wait())

    try:
        done, _ = await asyncio.wait(
            [scheduler_task, server_task, stop_wait_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        stop_event.set()
        server.should_exit = True
        for task in (scheduler_task, server_task, stop_wait_task):
            if task not in done:
                task.cancel()
        await asyncio.gather(scheduler_task, server_task, return_exceptions=True)
    finally:
        await bot.stop()
        storage.close()


def cli() -> None:
    """Synchronous CLI entrypoint."""
    asyncio.run(run_cloud_app())


if __name__ == "__main__":
    cli()
