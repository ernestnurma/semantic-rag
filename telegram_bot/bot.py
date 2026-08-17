import re
import sys
import html
import logging
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional
from telegram import Update, constants
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters
)

from config import TELEGRAM_BOT_TOKEN
from rag_engine import RAGEngine

# Logging setup
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger("CorporateRAGBot")

# Per-user session memory store (history, pending clarification)
USER_SESSIONS: Dict[int, Dict[str, Any]] = {}

# Global RAG engine instance
rag_engine: RAGEngine = None


def get_user_session(user_id: int) -> Dict[str, Any]:
    """
    Returns or initializes the user's session state.
    """
    if user_id not in USER_SESSIONS:
        USER_SESSIONS[user_id] = {
            "pending_clarification": None,
            "history": []
        }
    return USER_SESSIONS[user_id]


ALLOWED_TELEGRAM_TAGS = {
    "b", "strong", "i", "em", "u", "ins", "s", "strike", "del",
    "tg-spoiler", "a", "code", "pre", "blockquote", "tg-emoji", "span"
}


def balance_telegram_html(html_text: str) -> str:
    """
    Ensures that all allowed Telegram HTML tags in html_text are correctly balanced and closed
    in valid strict nested order. Escapes any disallowed HTML tags.
    """
    if not html_text:
        return ""

    tag_regex = re.compile(r"<(/)?([a-zA-Z0-9_\-]+)([^>]*)>")
    stack = []
    output = []
    last_idx = 0

    for match in tag_regex.finditer(html_text):
        is_closing = match.group(1) == "/"
        tag_name = match.group(2).lower()
        attrs = match.group(3)
        start, end = match.span()

        output.append(html_text[last_idx:start])
        last_idx = end

        if tag_name not in ALLOWED_TELEGRAM_TAGS:
            escaped_tag = html_text[start:end].replace("<", "&lt;").replace(">", "&gt;")
            output.append(escaped_tag)
            continue

        if not is_closing:
            stack.append((tag_name, f"<{tag_name}{attrs}>"))
            output.append(f"<{tag_name}{attrs}>")
        else:
            if tag_name in [t[0] for t in stack]:
                while stack:
                    top_tag, _ = stack.pop()
                    output.append(f"</{top_tag}>")
                    if top_tag == tag_name:
                        break
            else:
                # Extra closing tag without opening tag -> ignore
                pass

    output.append(html_text[last_idx:])

    while stack:
        top_tag, _ = stack.pop()
        output.append(f"</{top_tag}>")

    return "".join(output)


def convert_md_to_telegram_html(text: str) -> str:
    """
    Converts standard Markdown (headers, bold, italic, strikethrough, blockquotes, lists, code, tables, links)
    into valid, cleanly formatted, and strictly balanced Telegram HTML.
    Safely preserves existing valid Telegram HTML tags while escaping raw HTML special characters (<, >, &).
    """
    if not text:
        return ""

    # 1. Protect code blocks (```lang ... ```)
    code_blocks = []
    def save_code_block(m):
        lang = m.group(1) or ""
        code = m.group(2)
        code_blocks.append((lang, code))
        return f"\x00CB_{len(code_blocks)-1}\x00"

    text = re.sub(r"```(\w+)?\n?(.*?)```", save_code_block, text, flags=re.DOTALL)

    # 2. Protect inline code (`code`)
    inline_codes = []
    def save_inline_code(m):
        inline_codes.append(m.group(1))
        return f"\x00IC_{len(inline_codes)-1}\x00"

    text = re.sub(r"`([^`]+)`", save_inline_code, text)

    # 3. Protect existing valid Telegram HTML tags (<b>, <i>, <code>, <a href="...">, etc.)
    html_tags = []
    tag_regex = re.compile(r"<(/)?([a-zA-Z0-9_\-]+)([^>]*)>")
    def save_html_tag(m):
        tag_name = m.group(2).lower()
        if tag_name in ALLOWED_TELEGRAM_TAGS:
            html_tags.append(m.group(0))
            return f"\x00HT_{len(html_tags)-1}\x00"
        return m.group(0)

    text = tag_regex.sub(save_html_tag, text)

    # 4. Convert Markdown tables to clean readable list blocks
    lines = text.splitlines()
    new_lines = []
    in_table = False
    table_rows = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            if re.match(r"^\|[\s:\-|\+]+\|$", stripped):
                continue
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            table_rows.append(cells)
            in_table = True
        else:
            if in_table and table_rows:
                header = table_rows[0]
                for row in table_rows[1:]:
                    row_str = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if v)
                    new_lines.append(f"• {row_str}")
                table_rows.clear()
                in_table = False
            new_lines.append(line)

    if in_table and table_rows:
        header = table_rows[0]
        for row in table_rows[1:]:
            row_str = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if v)
            new_lines.append(f"• {row_str}")

    text = "\n".join(new_lines)

    # 5. Convert Horizontal rules (---, ***, ___)
    text = re.sub(r"^[ \t]*([*\-_])\1{2,}[ \t]*$", r"─────", text, flags=re.MULTILINE)

    # 6. Convert Bullet list markers (*, -, +) to '• '
    text = re.sub(r"^[ \t]*[\*\-\+]\s+", r"• ", text, flags=re.MULTILINE)

    # 7. Escape remaining raw HTML special characters (<, >, &)
    text = html.escape(text, quote=False)

    # 8. Convert Blockquotes (> text)
    def process_blockquotes(t: str) -> str:
        bq_lines = t.splitlines()
        res = []
        in_bq = []
        for line in bq_lines:
            if line.startswith("&gt; ") or line.startswith("&gt;"):
                content = re.sub(r"^&gt;\s?", "", line)
                in_bq.append(content)
            else:
                if in_bq:
                    res.append(f"<blockquote>{chr(10).join(in_bq)}</blockquote>")
                    in_bq = []
                res.append(line)
        if in_bq:
            res.append(f"<blockquote>{chr(10).join(in_bq)}</blockquote>")
        return "\n".join(res)

    text = process_blockquotes(text)

    # 9. Convert Headers (# Header)
    text = re.sub(r"^(#{1,6})\s+(.+)$", r"<b>\2</b>", text, flags=re.MULTILINE)

    # 10. Convert Markdown links [text](url) -> <a href="url">text</a>
    def convert_link(m):
        link_text, url = m.group(1), m.group(2)
        url_escaped = html.escape(url, quote=True)
        if url.startswith("http://") or url.startswith("https://") or url.startswith("tg://"):
            return f'<a href="{url_escaped}">{link_text}</a>'
        return f"<b>{link_text}</b>"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", convert_link, text)

    # 11. Convert Strikethrough ~~text~~ -> <s>text</s>
    text = re.sub(r"~~(.*?)~~", r"<s>\1</s>", text, flags=re.DOTALL)

    # 12. Convert Bold-Italic ***text*** or ___text___ -> <b><i>text</i></b>
    text = re.sub(r"(\*\*\*|___)(.*?)\1", r"<b><i>\2</i></b>", text, flags=re.DOTALL)

    # 13. Convert Bold **text** or __text__ -> <b>text</b>
    text = re.sub(r"(\*\*|__)(.*?)\1", r"<b>\2</b>", text, flags=re.DOTALL)

    # 14. Convert Italic *text* or _text_ -> <i>text</i>
    text = re.sub(r"(?<!\*)\*(?!\s|\*)([^\*\n]+?)(?<!\s|\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<![a-zA-Z0-9_])_(?!\s|_)([^_\n]+?)(?<!\s|_)_(?![a-zA-Z0-9_])", r"<i>\1</i>", text)

    # Clean up redundant nested bold tags like <b><b>...</b></b>
    text = re.sub(r"<b><b>(.*?)</b></b>", r"<b>\1</b>", text, flags=re.DOTALL)

    # 15. Restore protected HTML tags
    for i, tag in enumerate(html_tags):
        text = text.replace(f"\x00HT_{i}\x00", tag)

    # 16. Restore inline code
    for i, code in enumerate(inline_codes):
        escaped_code = html.escape(code, quote=False)
        text = text.replace(f"\x00IC_{i}\x00", f"<code>{escaped_code}</code>")

    # 17. Restore code blocks
    for i, (lang, code) in enumerate(code_blocks):
        escaped_code = html.escape(code, quote=False)
        if lang:
            tag = f'<pre><code class="language-{html.escape(lang, quote=True)}">{escaped_code}</code></pre>'
        else:
            tag = f"<pre>{escaped_code}</pre>"
        text = text.replace(f"\x00CB_{i}\x00", tag)

    # 18. Balance and sanitize final HTML tags
    return balance_telegram_html(text.strip())


def split_telegram_message(text: str, max_length: int = 3800) -> List[str]:
    """
    Splits long formatted text into Telegram-compliant message chunks (<= 3800 chars)
    respecting paragraph and line boundaries, ensuring all HTML tags in each chunk are balanced.
    """
    if len(text) <= max_length:
        return [balance_telegram_html(text)]

    tag_regex = re.compile(r"<(/)?([a-zA-Z0-9_\-]+)([^>]*)>")
    chunks = []
    lines = text.splitlines(keepends=True)

    current_chunk = []
    current_len = 0
    active_stack = []

    for line in lines:
        if current_len + len(line) > max_length and current_chunk:
            chunk_raw = "".join(current_chunk)
            closing_tags = "".join(f"</{t[0]}>" for t in reversed(active_stack))
            chunk_final = chunk_raw + closing_tags
            chunks.append(balance_telegram_html(chunk_final))

            opening_tags = "".join(t[1] for t in active_stack)
            current_chunk = [opening_tags, line]
            current_len = len(opening_tags) + len(line)
        else:
            current_chunk.append(line)
            current_len += len(line)

        for match in tag_regex.finditer(line):
            is_closing = match.group(1) == "/"
            tag_name = match.group(2).lower()
            if tag_name in ALLOWED_TELEGRAM_TAGS:
                if not is_closing:
                    active_stack.append((tag_name, match.group(0)))
                else:
                    if tag_name in [t[0] for t in active_stack]:
                        while active_stack:
                            top = active_stack.pop()
                            if top[0] == tag_name:
                                break

    if current_chunk:
        chunk_raw = "".join(current_chunk)
        chunks.append(balance_telegram_html(chunk_raw))

    return chunks


async def send_formatted_message(update: Update, text: str):
    """
    Sends response to user formatted cleanly as Telegram HTML.
    Falls back to clean plain text if HTML parsing encounters issues.
    """
    formatted_html = convert_md_to_telegram_html(text)
    chunks = split_telegram_message(formatted_html, max_length=3800)

    for chunk in chunks:
        if not chunk:
            continue
        try:
            await update.message.reply_text(
                chunk,
                parse_mode=constants.ParseMode.HTML,
                disable_web_page_preview=True
            )
        except Exception as exc:
            logger.warning(f"HTML parse mode failed ({exc}), falling back to plain text.")
            plain_text = re.sub(r"<[^>]+>", "", chunk)
            plain_text = html.unescape(plain_text)
            await update.message.reply_text(plain_text, disable_web_page_preview=True)


def add_user_interaction(user_id: int, user_query: str, bot_response: str):
    session = get_user_session(user_id)
    history = session["history"]
    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": bot_response})
    if len(history) > 10:
        session["history"] = history[-10:]


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_name = update.effective_user.first_name if update.effective_user else "Коллега"
    welcome_text = (
        f"👋 Привет, <b>{html.escape(user_name)}</b>!\n\n"
        "Я — твой помощник по внутренним документам и регламентам компании. "
        "Спроси меня что угодно — например, как оформить отпуск, куда подать заявку или что нужно для командировки.\n\n"
        "Я постараюсь ответить коротко и по делу. "
        "Если хочешь увидеть полный текст из документов — просто добавь слово <i>«подробно»</i>.\n\n"
        "💡 <b>Команды:</b>\n"
        "• /clear — начать диалог заново\n"
        "• /status — проверить статус системы\n"
        "• /help — справка"
    )
    await update.message.reply_text(welcome_text, parse_mode=constants.ParseMode.HTML)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    help_text = (
        "🤝 <b>Как мной пользоваться:</b>\n\n"
        "Просто напиши свой вопрос, как если бы спрашивал коллегу. Например:\n"
        "• <i>Как оформить отпуск?</i>\n"
        "• <i>Какие документы нужны для командировки?</i>\n"
        "• <i>Куда обращаться по вопросам ИБ?</i>\n\n"
        "Если вопрос широкий — я уточню пару деталей, чтобы дать точный ответ.\n"
        "Если нужен полный текст из документов — добавь слово <i>«подробно»</i>.\n\n"
        "🧹 /clear — сбросить историю диалога\n"
        "📊 /status — статус системы"
    )
    await update.message.reply_text(help_text, parse_mode=constants.ParseMode.HTML)



async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if user_id in USER_SESSIONS:
        USER_SESSIONS[user_id]["history"].clear()
        USER_SESSIONS[user_id]["pending_clarification"] = None
    await update.message.reply_text("🧹 История диалога и текущие уточнения успешно сброшены.", parse_mode=constants.ParseMode.HTML)


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    session = get_user_session(user_id)
    try:
        coll = rag_engine.qdrant.client.get_collection(rag_engine.qdrant.collection_name)
        status_msg = (
            f"✅ <b>Статус RAG Системы:</b>\n"
            f"• Векторная БД (Qdrant): Подключено (<code>{html.escape(str(rag_engine.qdrant.url))}</code>)\n"
            f"• Коллекция: <code>{html.escape(rag_engine.qdrant.collection_name)}</code>\n"
            f"• Всего векторов: {coll.points_count}\n"
            f"• Эмбеддинги: <code>Voyage AI ({html.escape(rag_engine.embedder.model)})</code>\n"
            f"• LLM Модель: <code>{html.escape(rag_engine.model_name)}</code>"
        )
    except Exception as exc:
        status_msg = f"⚠️ Ошибка подключения к Qdrant: {html.escape(str(exc))}"

    await update.message.reply_text(status_msg, parse_mode=constants.ParseMode.HTML)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return

    user_id = update.effective_user.id
    user_query = update.message.text.strip()
    session = get_user_session(user_id)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=constants.ChatAction.TYPING)

    try:
        is_comprehensive_req = rag_engine.is_comprehensive_request(user_query)

        # Case 1: User explicitly requests comprehensive/detailed response
        if is_comprehensive_req:
            session["pending_clarification"] = None
            result = await asyncio.to_thread(
                rag_engine.query,
                user_query=user_query,
                chat_history=session["history"],
                is_comprehensive=True
            )
            answer = result["answer"]
            add_user_interaction(user_id, user_query, answer)
            await send_formatted_message(update, answer)
            return

        # Case 2: User is answering a previously asked clarifying question
        pending = session.get("pending_clarification")
        if pending:
            original_query = pending["original_query"]
            clarifying_questions = pending["clarifying_questions"]
            session["pending_clarification"] = None

            refine_res = await asyncio.to_thread(
                rag_engine.refine_rag_prompt,
                original_query=original_query,
                clarifying_questions=clarifying_questions,
                user_response=user_query
            )

            refined_prompt = refine_res.get("refined_prompt", f"{original_query} ({user_query})")

            result = await asyncio.to_thread(
                rag_engine.query,
                user_query=user_query,
                chat_history=session["history"],
                is_comprehensive=False,
                refined_prompt=refined_prompt
            )

            add_user_interaction(user_id, f"{original_query} -> {user_query}", result["answer"])
            await send_formatted_message(update, result["answer"])
            return

        # Case 3: New query - search first, then decide if clarification is needed
        query_vector = await asyncio.to_thread(rag_engine.embedder.get_embedding, user_query)
        retrieved_chunks = await asyncio.to_thread(
            rag_engine.qdrant.search,
            query_vector=query_vector,
            limit=5
        )

        clarify_info = await asyncio.to_thread(
            rag_engine.analyze_and_clarify,
            user_query=user_query,
            retrieved_chunks=retrieved_chunks,
            chat_history=session["history"]
        )

        if clarify_info.get("needs_clarification"):
            session["pending_clarification"] = {
                "original_query": user_query,
                "clarifying_questions": clarify_info["clarifying_questions"],
                "initial_chunks": retrieved_chunks
            }

            questions_text = clarify_info["clarifying_questions"]
            clarify_msg = (
                f"🤔 Чтобы дать точный ответ, уточни пару моментов:\n\n"
                f"{questions_text}\n\n"
                f"💡 <i>Или напиши <b>«подробно»</b> — и я выдам всё, что нашёл по этой теме.</i>"
            )
            await send_formatted_message(update, clarify_msg)
            return

        # Query is specific enough -> answer directly
        result = await asyncio.to_thread(
            rag_engine.query,
            user_query=user_query,
            chat_history=session["history"],
            is_comprehensive=False,
            pre_retrieved_chunks=retrieved_chunks
        )

        answer = result["answer"]
        add_user_interaction(user_id, user_query, answer)
        await send_formatted_message(update, answer)

    except Exception as exc:
        logger.error(f"Error handling query '{user_query}': {exc}", exc_info=True)
        await update.message.reply_text(
            f"⚠️ Упс, что-то пошло не так: {html.escape(str(exc))}\nПопробуй ещё раз чуть позже.",
            parse_mode=constants.ParseMode.HTML
        )


def main():
    global rag_engine
    if not TELEGRAM_BOT_TOKEN:
        print("Error: TELEGRAM_BOT_TOKEN is missing in .env or config.py", file=sys.stderr)
        sys.exit(1)

    print("Initializing RAG Engine (Voyage AI + Qdrant + DeepSeek)...")
    try:
        rag_engine = RAGEngine()
        print("RAG Engine initialized successfully.")
    except Exception as exc:
        print(f"Failed to initialize RAG Engine: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Starting Telegram Bot...")
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(CommandHandler("status", status_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot is up and polling for messages...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
