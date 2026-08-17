import unittest
from unittest.mock import MagicMock, patch, AsyncMock
from bot import (
    get_user_session,
    convert_md_to_telegram_html,
    balance_telegram_html,
    split_telegram_message,
    clear_command,
    handle_message,
    USER_SESSIONS
)

class TestBotHandlers(unittest.TestCase):
    def setUp(self):
        USER_SESSIONS.clear()

    def test_get_user_session(self):
        session = get_user_session(12345)
        self.assertIsNone(session["pending_clarification"])
        self.assertEqual(session["history"], [])

    def test_convert_md_to_telegram_html(self):
        md = "### Header\nThis is **bold** and *italic* and [link](https://example.com)"
        html_out = convert_md_to_telegram_html(md)
        self.assertIn("<b>Header</b>", html_out)
        self.assertIn("<b>bold</b>", html_out)
        self.assertIn('href="https://example.com"', html_out)

    def test_convert_md_advanced_formatting(self):
        # Bullet list with bold and italic
        md1 = "* **Item 1**: description of *part 1*\n* **Item 2**: description"
        out1 = convert_md_to_telegram_html(md1)
        self.assertIn("• <b>Item 1</b>: description of <i>part 1</i>", out1)
        self.assertIn("• <b>Item 2</b>: description", out1)

        # Blockquote
        md2 = "> Note line 1\n> Note line 2"
        out2 = convert_md_to_telegram_html(md2)
        self.assertEqual(out2, "<blockquote>Note line 1\nNote line 2</blockquote>")

        # Strikethrough
        md3 = "~~deleted text~~"
        out3 = convert_md_to_telegram_html(md3)
        self.assertEqual(out3, "<s>deleted text</s>")

        # Link with quotes in URL
        md4 = '[Link](https://example.com/search?q="test")'
        out4 = convert_md_to_telegram_html(md4)
        self.assertIn('href="https://example.com/search?q=&quot;test&quot;"', out4)

        # Code block with language tag
        md5 = "```python\ndef test():\n    return 42\n```"
        out5 = convert_md_to_telegram_html(md5)
        self.assertIn('<pre><code class="language-python">def test():\n    return 42\n</code></pre>', out5)

        # Bold-Italic
        md6 = "***Bold and italic***"
        out6 = convert_md_to_telegram_html(md6)
        self.assertEqual(out6, "<b><i>Bold and italic</i></b>")

    def test_convert_md_existing_html_preservation(self):
        # Clarification prompt with existing <b> and <i> tags
        clarify_msg = (
            "🔍 <b>Для предоставления точного и компактного ответа требуется уточнение:</b>\n\n"
            "Уточните, пожалуйста, какой именно отпуск вас интересует: 1) трудовой отпуск...\n\n"
            "💡 <i>Ответьте на уточняющий вопрос или напишите <b>«подробно»</b> для получения полного текста.</i>"
        )
        out = convert_md_to_telegram_html(clarify_msg)
        self.assertIn("<b>Для предоставления точного и компактного ответа требуется уточнение:</b>", out)
        self.assertIn("<i>Ответьте на уточняющий вопрос или напишите <b>«подробно»</b> для получения полного текста.</i>", out)
        self.assertNotIn("&lt;b&gt;", out)
        self.assertNotIn("&lt;i&gt;", out)

        # Mixed HTML and Markdown with special chars
        mixed = "<b>Title</b>\nHere is **bold markdown** & <i>italic html</i> with x < 5"
        out_mixed = convert_md_to_telegram_html(mixed)
        self.assertIn("<b>Title</b>", out_mixed)
        self.assertIn("<b>bold markdown</b>", out_mixed)
        self.assertIn("<i>italic html</i>", out_mixed)
        self.assertIn("x &lt; 5", out_mixed)

    def test_balance_telegram_html(self):
        # Unclosed tag balancing
        self.assertEqual(balance_telegram_html("<b><i>Text</b>"), "<b><i>Text</i></b>")
        # Disallowed tag escaping
        self.assertEqual(balance_telegram_html("Text <invalid> test"), "Text &lt;invalid&gt; test")

    def test_split_telegram_message_html(self):
        long_html = "<b>Title</b>\n<pre><code class=\"language-python\">\n" + ("print('line')\n" * 150) + "</code></pre>"
        chunks = split_telegram_message(long_html, max_length=500)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            # Each chunk must be valid balanced HTML containing matching open/close tags
            self.assertEqual(chunk.count("<pre>"), chunk.count("</pre>"))

    @patch("bot.rag_engine")
    async def async_test_handle_message_comprehensive(self, mock_rag):
        mock_rag.is_comprehensive_request.return_value = True
        mock_rag.query.return_value = {
            "answer": "Подробная выдержка из документа...",
            "sources": []
        }

        update = MagicMock()
        update.effective_user.id = 100
        update.message.text = "Расскажи подробно про открытие счета"
        update.message.reply_text = AsyncMock()

        context = MagicMock()
        context.bot.send_chat_action = AsyncMock()

        await handle_message(update, context)

        mock_rag.query.assert_called_once()
        call_kwargs = mock_rag.query.call_args.kwargs
        self.assertTrue(call_kwargs.get("is_comprehensive"))

    @patch("bot.rag_engine")
    async def async_test_handle_message_clarification_flow(self, mock_rag):
        mock_rag.is_comprehensive_request.return_value = False
        mock_rag.embedder.get_embedding.return_value = [0.1] * 1024
        mock_rag.qdrant.search.return_value = [{"doc_title": "Doc1", "text": "Content"}]
        mock_rag.analyze_and_clarify.return_value = {
            "needs_clarification": True,
            "clarifying_questions": "1. ФЛ или ЮЛ?"
        }

        update = MagicMock()
        update.effective_user.id = 200
        update.message.text = "Документы для счета"
        update.message.reply_text = AsyncMock()

        context = MagicMock()
        context.bot.send_chat_action = AsyncMock()

        # Step 1: Initial query -> triggers clarification
        await handle_message(update, context)
        session = get_user_session(200)
        self.assertIsNotNone(session["pending_clarification"])
        self.assertEqual(session["pending_clarification"]["original_query"], "Документы для счета")

        # Step 2: User responds to clarification -> triggers prompt refinement & RAG
        mock_rag.refine_rag_prompt.return_value = {
            "refined_prompt": "Перечень документов для открытия счета Юридическому лицу"
        }
        mock_rag.query.return_value = {
            "answer": "Компактный точный ответ для ЮЛ...",
            "sources": []
        }

        update2 = MagicMock()
        update2.effective_user.id = 200
        update2.message.text = "Юридическое лицо"
        update2.message.reply_text = AsyncMock()

        await handle_message(update2, context)
        self.assertIsNone(session["pending_clarification"])
        
        # Check that query was called with refined prompt
        query_kwargs = mock_rag.query.call_args.kwargs
        self.assertEqual(query_kwargs.get("refined_prompt"), "Перечень документов для открытия счета Юридическому лицу")

        # Verify enhanced prompt string is HIDDEN from output sent to user
        sent_args = update2.message.reply_text.call_args[0][0]
        self.assertNotIn("Оптимизированный запрос", sent_args)
        self.assertEqual(sent_args, "Компактный точный ответ для ЮЛ...")

    @patch("bot.rag_engine")
    async def async_test_handle_message_auto_flow(self, mock_rag):
        mock_rag.is_comprehensive_request.return_value = False
        mock_rag.embedder.get_embedding.return_value = [0.1] * 1024
        mock_rag.qdrant.search.return_value = [{"doc_title": "Doc1", "text": "Content"}]
        mock_rag.analyze_and_clarify.return_value = {
            "needs_clarification": False,
            "clarifying_questions": ""
        }
        mock_rag.query.return_value = {
            "answer": "Короткий понятный ответ...",
            "sources": []
        }

        update = MagicMock()
        update.effective_user.id = 300
        update.message.text = "Как оформить отпуск?"
        update.message.reply_text = AsyncMock()

        context = MagicMock()
        context.bot.send_chat_action = AsyncMock()

        await handle_message(update, context)
        mock_rag.query.assert_called_once()

    def test_async_wrapper(self):
        import asyncio
        asyncio.run(self.async_test_handle_message_comprehensive())
        asyncio.run(self.async_test_handle_message_clarification_flow())
        asyncio.run(self.async_test_handle_message_auto_flow())

if __name__ == "__main__":
    unittest.main()

