import os
import sys
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from embeddings import VoyageEmbeddingClient
from qdrant_manager import QdrantManager

class RAGEngine:
    """
    Retrieval-Augmented Generation (RAG) Engine using Voyage AI embeddings,
    Qdrant vector search, and DeepSeek LLM.
    Supports interactive query clarification, prompt refinement/editing,
    and compact vs comprehensive answer modes.
    """
    def __init__(
        self,
        voyage_client: Optional[VoyageEmbeddingClient] = None,
        qdrant_manager: Optional[QdrantManager] = None
    ):
        self.embedder = voyage_client or VoyageEmbeddingClient()
        self.qdrant = qdrant_manager or QdrantManager()

        if not DEEPSEEK_API_KEY:
            raise ValueError("DEEPSEEK_API_KEY is not set in environment or config.py")

        self.llm_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL
        )
        self.model_name = DEEPSEEK_MODEL

    def _extract_json(self, response_text: str) -> Dict[str, Any]:
        """
        Extracts JSON dictionary safely from LLM output string.
        """
        if not response_text:
            return {}
        cleaned = re.sub(r"^```(?:json)?\s*", "", response_text.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"(\{.*\})", response_text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except Exception:
                    pass
            return {}

    def is_comprehensive_request(self, user_query: str) -> bool:
        """
        Checks if the user query explicitly asks for comprehensive/detailed text.
        """
        comprehensive_keywords = [
            "подробно", "полно", "развернуто", "детально", "полный ответ",
            "полный текст", "со всеми деталями", "максимально подробно",
            "исчерпывающий", "подробная инструкция", "все нюансы", "подробнее",
            "comprehensive", "in detail", "detailed", "full text", "full details"
        ]
        query_lower = user_query.lower()
        return any(kw in query_lower for kw in comprehensive_keywords)

    def build_context_prompt(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved document chunks into a structured prompt context.
        """
        if not retrieved_chunks:
            return "Релевантная документация в базе знаний не найдена."

        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            doc_title = chunk.get("doc_title", "Документ")
            file_path = chunk.get("file_path", "")
            breadcrumb = chunk.get("section_breadcrumb", "")
            content = chunk.get("raw_content", chunk.get("text", ""))

            header = f"--- [ИСТОЧНИК #{idx}: {doc_title} | Раздел: {breadcrumb} | Файл: {file_path}] ---"
            block = f"{header}\n{content}\n"
            context_blocks.append(block)

        return "\n".join(context_blocks)

    def analyze_and_clarify(
        self,
        user_query: str,
        retrieved_chunks: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Analyzes vector DB search results and formulates specific clarifying questions
        if the query is broad or has multiple options/categories in the retrieved documents.
        """
        if not retrieved_chunks:
            return {
                "needs_clarification": False,
                "clarifying_questions": "",
                "reason": "Документы не найдены."
            }

        context_str = self.build_context_prompt(retrieved_chunks)

        system_instruction = (
            "Ты — дружелюбный помощник коллег по внутренним документам компании.\n"
            "Проанализируй вопрос пользователя и найденные фрагменты документов.\n\n"
            "ЗАДАЧА:\n"
            "Определи, достаточно ли конкретен вопрос для немедленного ответа, "
            "или в найденных документах есть несколько вариантов/категорий (например: физические/юридические лица, "
            "резиденты/нерезиденты, тип счета, порядок обращения, виды операций).\n\n"
            "ПРАВИЛА:\n"
            "1. Если вопрос широкий или есть разветвления в документах:\n"
            "   Установи 'needs_clarification': true и составь 1-3 коротких уточняющих вопроса простым языком, как коллега коллеге, с вариантами из документов.\n"
            "2. Если вопрос уже конкретен:\n"
            "   Установи 'needs_clarification': false.\n\n"
            "ВЫВОД СТРОГО В ФОРМАТЕ JSON:\n"
            "{\n"
            '  "needs_clarification": true,\n'
            '  "clarifying_questions": "Текст вопросов с вариантами",\n'
            '  "reason": "Причина уточнения"\n'
            "}"
            )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"ФРАГМЕНТЫ БАЗЫ ЗНАНИЙ:\n{context_str}\n\nВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{user_query}"}
        ]

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=600
            )
            raw_text = response.choices[0].message.content
            data = self._extract_json(raw_text)

            return {
                "needs_clarification": bool(data.get("needs_clarification", False)),
                "clarifying_questions": data.get("clarifying_questions", "Уточни, пожалуйста, детали."),
                "reason": data.get("reason", "")
            }
        except Exception as exc:
            return {
                "needs_clarification": False,
                "clarifying_questions": "",
                "reason": f"Failed to analyze: {exc}"
            }

    def refine_rag_prompt(
        self,
        original_query: str,
        clarifying_questions: str,
        user_response: str
    ) -> Dict[str, str]:
        """
        Edits and optimizes the user's final prompt for RAG retrieval after specifications are provided.
        Combines original query, asked clarifications, and user's answers into a high-retrieval query.
        """
        system_instruction = (
            "Вы — эксперт по оптимизации поисковых запросов для векторных баз данных (RAG Query Optimizer).\n"
            "Ваша задача — скомпоновать и переписать идеальный поисковый запрос для векторного поиска в Qdrant на основе исходного вопроса, заданных уточнений и ответа пользователя.\n\n"
            "ПРАВИЛА:\n"
            "1. Сформулируйте богатый ключевыми словами и терминами поисковый запрос (Refined RAG Prompt).\n"
            "2. Укажите конкретную категорию, субъект, вид деятельности, тип документов или операций.\n"
            "3. Запрос должен быть строго на русском языке в формате развернутого предметного поискового описания.\n\n"
            "ВЫВОД СТРОГО В JSON:\n"
            "{\n"
            '  "refined_prompt": "Улучшенная формулировка запроса",\n'
            '  "explanation": "Краткое объяснение изменений"\n'
            "}"
        )

        prompt_input = (
            f"ИСХОДНЫЙ ВОПРОС: {original_query}\n"
            f"УТОЧНЯЮЩИЕ ВОПРОСЫ: {clarifying_questions}\n"
            f"ОТВЕТ И УТОЧНЕНИЯ ПОЛЬЗОВАТЕЛЯ: {user_response}"
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt_input}
                ],
                temperature=0.2,
                max_tokens=400
            )
            raw_text = response.choices[0].message.content
            data = self._extract_json(raw_text)

            refined = data.get("refined_prompt")
            if not refined:
                refined = f"{original_query} ({user_response})"

            return {
                "refined_prompt": refined,
                "explanation": data.get("explanation", "")
            }
        except Exception:
            return {
                "refined_prompt": f"{original_query} ({user_response})",
                "explanation": "Синтез на основе исходного запроса и ответа"
            }

    def query(
        self,
        user_query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        department_filter: Optional[str] = None,
        is_comprehensive: bool = False,
        refined_prompt: Optional[str] = None,
        pre_retrieved_chunks: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Performs vector search in Qdrant and generates LLM answer via DeepSeek.
        Supports concise (default) and comprehensive answer modes.
        """
        search_query = refined_prompt if refined_prompt else user_query

        if pre_retrieved_chunks is not None and not refined_prompt:
            retrieved_chunks = pre_retrieved_chunks
        else:
            # 1. Embed query
            query_vector = self.embedder.get_embedding(search_query)

            # 2. Search Qdrant
            retrieved_chunks = self.qdrant.search(
                query_vector=query_vector,
                limit=top_k,
                department=department_filter
            )

        # 3. Build context
        context_str = self.build_context_prompt(retrieved_chunks)

        if is_comprehensive:
            system_instruction = (
                "Ты — дружелюбный помощник коллег по внутренним документам и регламентам компании. "
                "Коллега просит полный развёрнутый ответ. Дай максимально подробный, структурированный ответ "
                "на основе найденных документов.\n\n"
                "ПРАВИЛА:\n"
                "1. Используй ТОЛЬКО информацию из предоставленных фрагментов документов.\n"
                "2. Структурируй ответ с подзаголовками, списками и выделением ключевых моментов.\n"
                "3. В конце укажи источники (название документа и раздел).\n"
                "4. Пиши простым, понятным языком — как объясняешь коллеге.\n"
                "5. Если в документах нет ответа — честно скажи об этом."
            )
            max_tokens = 1800
            temp = 0.2
        else:
            system_instruction = (
                "Ты — дружелюбный помощник коллег по внутренним документам и регламентам компании. "
                "Отвечай КОРОТКО и ПО ДЕЛУ, как если бы коллега спросил тебя в коридоре.\n\n"
                "ПРАВИЛА:\n"
                "1. Давай конкретные, практичные ответы: что сделать, куда пойти, какой бланк заполнить, кому отдать.\n"
                "2. Пиши просто и дружелюбно, без канцелярита и бюрократии.\n"
                "3. Используй ТОЛЬКО информацию из предоставленных фрагментов документов.\n"
                "4. Если нужно — используй короткие списки для шагов.\n"
                "5. В конце кратко укажи источник (название документа).\n"
                "6. Если в документах нет ответа — честно скажи, что не нашёл информацию по этой теме."
            )
            max_tokens = 800
            temp = 0.15

        messages = [{"role": "system", "content": system_instruction}]

        if chat_history:
            messages.extend(chat_history[-6:])

        user_message_content = (
            f"КОНТЕКСТ ИЗ НОРМАТИВНЫХ ДОКУМЕНТОВ БАНКА:\n{context_str}\n\n"
            f"ВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{user_query}"
        )
        if refined_prompt and refined_prompt != user_query:
            user_message_content += f"\n(Уточненная спецификация поиска: {refined_prompt})"

        messages.append({"role": "user", "content": user_message_content})

        # 4. DeepSeek LLM Inference
        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temp,
            max_tokens=max_tokens
        )

        answer_text = response.choices[0].message.content

        return {
            "answer": answer_text,
            "sources": [
                {
                    "doc_title": c.get("doc_title"),
                    "section_breadcrumb": c.get("section_breadcrumb"),
                    "file_path": c.get("file_path"),
                    "score": c.get("score")
                }
                for c in retrieved_chunks
            ],
            "raw_retrieved": retrieved_chunks,
            "search_query_used": search_query
        }
