import asyncio
import json
import logging
import os
import threading
from collections import defaultdict, deque
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

from ddgs import DDGS
from dotenv import load_dotenv
from openai import AsyncOpenAI
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bot")

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_TOOL_ROUNDS = 3
HISTORY_SIZE = 12

client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
history = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information. "
            "Use it for news, prices, recent events, or anything you are unsure about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short search query"}
                },
                "required": ["query"],
            },
        },
    }
]


def system_prompt() -> str:
    return (
        "You are a smart, friendly assistant inside Telegram. "
        "Reply in the same language and dialect the user writes in. "
        "Be concise and clear. "
        f"Today's date is {date.today().isoformat()}. "
        "When you are not sure or the question is about recent info, use web_search. "
        "After searching, answer from the results and list the source links at the end."
    )


def _search(query: str) -> str:
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:  # noqa: BLE001
        return f"Search failed: {e}"
    if not results:
        return "No results."
    return "\n\n".join(
        f"[{i}] {r.get('title')}\n{r.get('body')}\n{r.get('href')}"
        for i, r in enumerate(results, 1)
    )


async def web_search(query: str) -> str:
    return await asyncio.to_thread(_search, query)


async def ask_llm(chat_id: int, text: str) -> str:
    history[chat_id].append({"role": "user", "content": text})
    messages = [{"role": "system", "content": system_prompt()}, *history[chat_id]]

    for _ in range(MAX_TOOL_ROUNDS + 1):
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.5,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or "..."
            history[chat_id].append({"role": "assistant", "content": answer})
            return answer

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
                result = await web_search(args.get("query", ""))
            except Exception as e:  # noqa: BLE001
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "معرفتش أوصل لإجابة كاملة، جرب تسأل بطريقة تانية."


def split_text(text: str, limit: int = 4000):
    while text:
        yield text[:limit]
        text = text[limit:]


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "أهلاً! أنا بوت ذكاء اصطناعي وببحث في النت. اسألني أي حاجة.\n"
        "/reset لمسح المحادثة."
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    history.pop(update.effective_chat.id, None)
    await update.message.reply_text("تم مسح المحادثة.")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    try:
        answer = await ask_llm(chat_id, update.message.text)
    except Exception:  # noqa: BLE001
        log.exception("LLM error")
        answer = "حصلت مشكلة، جرب تاني بعد شوية."
    for part in split_text(answer):
        await update.message.reply_text(part, disable_web_page_preview=True)


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


def start_health_server():
    port = os.getenv("PORT")
    if not port:
        return
    server = HTTPServer(("0.0.0.0", int(port)), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Health server on port %s", port)


def main():
    start_health_server()
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    log.info("Bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
