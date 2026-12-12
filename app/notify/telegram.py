"""Telegram alert notifier using plain httpx calls (disabled unless env vars are set)."""

import logging

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


def send_telegram_alert(
    text: str,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> bool:
    """Send an alert message to Telegram when bot token and chat ID are configured.

    Returns True on delivery, False when disabled or delivery fails.
    """
    cfg = settings or get_settings()
    token = cfg.telegram_bot_token.strip()
    chat_id = cfg.telegram_chat_id.strip()
    if not token or not chat_id:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
    }
    try:
        if client is not None:
            resp = client.post(url, json=payload, timeout=5.0)
            resp.raise_for_status()
        else:
            with httpx.Client(timeout=5.0) as http_client:
                resp = http_client.post(url, json=payload)
                resp.raise_for_status()
        return True
    except Exception as exc:
        logger.warning("Failed to send Telegram alert", extra={"error": str(exc)})
        return False
