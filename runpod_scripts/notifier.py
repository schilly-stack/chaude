import os
import traceback
import requests

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")

def send_notification(message: str):
    if not DISCORD_WEBHOOK_URL:
        print(f"[NO WEBHOOK] {message}")
        return
    try:
        requests.post(
            DISCORD_WEBHOOK_URL,
            json={"content": message[:1900]},
            timeout=10,
        )
    except Exception:
        pass

def notify_on_crash(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            tb = traceback.format_exc()
            send_notification(f"⚠️ Crash in {func.__name__}:\n```\n{tb[-1500:]}\n```")
            raise
    return wrapper
