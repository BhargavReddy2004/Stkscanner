"""
Telegram stock Q&A bot
----------------------
You send a stock name to your bot in Telegram, for example:
      reliance          tata motors          analyse infy          HDFCBANK prediction
and it replies with the chart analysis, news, history and outlook for that stock.

Two ways to run it:
  * GitHub Actions (automatic, no laptop):   python ask_bot.py --duration 285
        started every 5 minutes by .github/workflows/ask.yml, listens for ~5 minutes each time.
  * Your laptop (instant replies while it runs):   python ask_bot.py

Only messages from YOUR chat (TELEGRAM_CHAT_ID) are answered. Everyone else is ignored.
"""

import os
import sys
import time

import requests

import analyze as A

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT = str(os.environ.get("TELEGRAM_CHAT_ID", ""))
BASE = f"https://api.telegram.org/bot{TOKEN}"

HELP = ("Send me a stock name or NSE symbol and I'll reply with its analysis and outlook.\n\n"
        "Examples:\n  reliance\n  tata motors\n  analyse infosys\n  HDFCBANK\n\n"
        "Any NSE stock works, not only F&O stocks. Replies take 10-20 seconds.")


def call(method, **params):
    r = requests.post(f"{BASE}/{method}", data=params, timeout=45)
    return r.json()


def send(text):
    for i in range(0, len(text), 3900):  # Telegram's limit is 4096 characters
        call("sendMessage", chat_id=CHAT, text=text[i:i + 3900])


def reply_for(text):
    t = text.strip()
    if t.lower() in ("/start", "/help", "help", "hi", "hello", "hey"):
        return HELP
    return A.analyze(t)


def handle(update):
    msg = update.get("message") or update.get("edited_message")
    if not msg or str(msg.get("chat", {}).get("id")) != CHAT:
        return  # not you: stay silent
    text = msg.get("text")
    if not text:
        send("Please send the stock name as text.")
        return
    if text.strip().lower() not in ("/start", "/help", "help", "hi", "hello", "hey"):
        send("Analysing, one moment...")
    try:
        send(reply_for(text))
    except Exception as e:  # never let one bad message stop the bot
        print("error:", e)
        send("Sorry, something went wrong analysing that. Please try again in a minute.")


def listen(duration=None):
    if not TOKEN or not CHAT:
        sys.exit("Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID first.")
    end = time.time() + duration if duration else None
    offset = None
    print("Listening for Telegram messages ...")
    while end is None or time.time() < end:
        wait = 25 if end is None else int(max(1, min(25, end - time.time())))
        try:
            data = call("getUpdates", timeout=wait, offset=offset if offset is not None else "")
        except Exception as e:
            print("poll error:", e)
            time.sleep(5)
            continue
        if not data.get("ok"):
            print("Telegram said:", data)
            time.sleep(5)
            continue
        updates = data.get("result", [])
        if updates:
            offset = updates[-1]["update_id"] + 1
            try:  # confirm receipt first, so a slow analysis can never cause a repeated reply
                call("getUpdates", timeout=0, offset=offset)
            except Exception:
                pass
            for u in updates:
                handle(u)


if __name__ == "__main__":
    dur = None
    if "--duration" in sys.argv:
        dur = int(sys.argv[sys.argv.index("--duration") + 1])
    listen(dur)
