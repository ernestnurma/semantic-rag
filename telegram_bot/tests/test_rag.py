import sys
import unittest
from unittest.mock import MagicMock, patch

from rag_engine import RAGEngine

class TestRAGEngineFeatures(unittest.TestCase):
    def setUp(self):
        self.mock_embedder = MagicMock()
        self.mock_embedder.get_embedding.return_value = [0.1] * 1024
        
        self.mock_qdrant = MagicMock()
        self.mock_qdrant.search.return_value = [
            {
                "doc_title": "Положение об открытии счетов",
                "section_breadcrumb": "Раздел 2. Документы для ЮЛ",
                "file_path": "docs/accounts.pdf",
                "raw_content": "Для открытия счета юридическому лицу необходимо предоставить устав, ОГРН, ИНН и карточку с образцами подписей.",
                "score": 0.92
            },
            {
                "doc_title": "Положение об открытии счетов",
                "section_breadcrumb": "Раздел 3. Документы для ФЛ",
                "file_path": "docs/accounts.pdf",
                "raw_content": "Для открытия счета физическому лицу требуется паспорт гражданина РФ и заявление.",
                "score": 0.88
            }
        ]

    @patch("rag_engine.OpenAI")
    def test_is_comprehensive_request(self, mock_openai):
        engine = RAGEngine(voyage_client=self.mock_embedder, qdrant_manager=self.mock_qdrant)
        
        # Test comprehensive keywords
        self.assertTrue(engine.is_comprehensive_request("Расскажи подробно про открытие счета"))
        self.assertTrue(engine.is_comprehensive_request("Дай полный текст регламента"))
        self.assertTrue(engine.is_comprehensive_request("Детально распиши требования"))
        self.assertTrue(engine.is_comprehensive_request("Give me a comprehensive guide"))
        
        # Test standard broad query
        self.assertFalse(engine.is_comprehensive_request("Какие документы нужны для открытия счета?"))
        self.assertFalse(engine.is_comprehensive_request("Сколько стоит обслуживание?"))

    @patch("rag_engine.OpenAI")
    def test_extract_json(self, mock_openai):
        engine = RAGEngine(voyage_client=self.mock_embedder, qdrant_manager=self.mock_qdrant)
        
        # Clean json string
        json_str = '{"needs_clarification": true, "clarifying_questions": "ЮЛ или ФЛ?"}'
        res = engine._extract_json(json_str)
        self.assertTrue(res.get("needs_clarification"))
        self.assertEqual(res.get("clarifying_questions"), "ЮЛ или ФЛ?")
        
        # Markdown json string
        md_json = '```json\n{"refined_prompt": "Документы для ЮЛ"}\n```'
        res2 = engine._extract_json(md_json)
        self.assertEqual(res2.get("refined_prompt"), "Документы для ЮЛ")

    @patch("rag_engine.OpenAI")
    def test_analyze_and_clarify(self, mock_openai_cls):
        mock_llm = MagicMock()
        mock_openai_cls.return_value = mock_llm
        
        mock_completion = MagicMock()
        mock_completion.choices = [
            MagicMock(message=MagicMock(content='{"needs_clarification": true, "clarifying_questions": "Вы открываете счет как ЮЛ или ФЛ?", "reason": "Разные документы для ЮЛ и ФЛ"}'))
        ]
        mock_llm.chat.completions.create.return_value = mock_completion

        engine = RAGEngine(voyage_client=self.mock_embedder, qdrant_manager=self.mock_qdrant)
        result = engine.analyze_and_clarify(
            user_query="Какие документы нужны для открытия счета?",
            retrieved_chunks=self.mock_qdrant.search.return_value
        )

        self.assertTrue(result["needs_clarification"])
        self.assertIn("ЮЛ или ФЛ", result["clarifying_questions"])

    @patch("rag_engine.OpenAI")
    def test_refine_rag_prompt(self, mock_openai_cls):
        mock_llm = MagicMock()
        mock_openai_cls.return_value = mock_llm
        
        mock_completion = MagicMock()
        mock_completion.choices = [
            MagicMock(message=MagicMock(content='{"refined_prompt": "Перечень документов для открытия банковского счета юридическому лицу - резиденту", "explanation": "Добавлено уточнение по ЮЛ и резидентству"}'))
        ]
        mock_llm.chat.completions.create.return_value = mock_completion

        engine = RAGEngine(voyage_client=self.mock_embedder, qdrant_manager=self.mock_qdrant)
        res = engine.refine_rag_prompt(
            original_query="Какие документы нужны для открытия счета?",
            clarifying_questions="Юридическому или физическому лицу?",
            user_response="Для юридического лица - резидента"
        )

        self.assertEqual(res["refined_prompt"], "Перечень документов для открытия банковского счета юридическому лицу - резиденту")

    @patch("rag_engine.OpenAI")
    def test_query_compact_and_comprehensive(self, mock_openai_cls):
        mock_llm = MagicMock()
        mock_openai_cls.return_value = mock_llm
        
        mock_completion = MagicMock()
        mock_completion.choices = [
            MagicMock(message=MagicMock(content="Вот точный перечень документов..."))
        ]
        mock_llm.chat.completions.create.return_value = mock_completion

        engine = RAGEngine(voyage_client=self.mock_embedder, qdrant_manager=self.mock_qdrant)
        
        # Test compact query with refined prompt
        res_compact = engine.query(
            user_query="Юридическое лицо",
            refined_prompt="Перечень документов для открытия счета ЮЛ",
            is_comprehensive=False
        )
        self.assertEqual(res_compact["answer"], "Вот точный перечень документов...")
        self.assertEqual(res_compact["search_query_used"], "Перечень документов для открытия счета ЮЛ")

        # Test comprehensive query
        res_comp = engine.query(
            user_query="Расскажи подробно про открытие счета ЮЛ",
            is_comprehensive=True
        )
        self.assertEqual(res_comp["answer"], "Вот точный перечень документов...")



if __name__ == "__main__":
    unittest.main()
