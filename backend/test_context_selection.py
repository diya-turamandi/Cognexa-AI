import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

from app.schemas.chat import ChatRequest
from app.services.context_service import (
    extract_citation_ids,
    format_context_block,
    select_context,
    validate_answer_citations,
)


def valid_chunk(index, text="Document text", rerank_score=0.9):
    return {
        "document_id": "doc-1",
        "filename": "resume.pdf",
        "page": index + 1,
        "chunk_index": index,
        "text": text,
        "rerank_score": rerank_score,
    }


class ContextSelectionTests(unittest.TestCase):

    def test_selects_best_five_valid_unique_chunks(self):
        chunks = [
            valid_chunk(0, rerank_score=0.99),
            valid_chunk(1, rerank_score=0.88),
            valid_chunk(2, rerank_score=0.77),
            valid_chunk(3, rerank_score=0.66),
            valid_chunk(4, rerank_score=0.55),
            valid_chunk(5, rerank_score=0.44),
        ]

        context, sources = select_context(chunks, effective_budget=100000)

        self.assertEqual(len(sources), 5)
        self.assertEqual([source["chunk_index"] for source in sources], [0, 1, 2, 3, 4])
        self.assertIn("[S1]", context)
        self.assertIn("[S5]", context)

    def test_removes_duplicate_chunks(self):
        chunks = [
            valid_chunk(0, rerank_score=0.5),
            valid_chunk(0, rerank_score=0.9),
        ]

        context, sources = select_context(chunks, effective_budget=100000)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["rerank_score"], 0.9)

    def test_removes_empty_and_malformed_chunks(self):
        chunks = [
            None,
            {},
            {"document_id": "doc-1", "chunk_index": 0, "text": "   ", "rerank_score": 0.8},
            {"document_id": "", "chunk_index": 1, "text": "invalid", "rerank_score": 0.7},
            valid_chunk(2, rerank_score=0.6),
        ]

        context, sources = select_context(chunks, effective_budget=100000)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["chunk_index"], 2)

    def test_complete_formatted_context_length_respects_budget(self):
        chunk = valid_chunk(0)
        block = format_context_block("S1", chunk)

        context, sources = select_context([chunk], effective_budget=len(block))

        self.assertEqual(len(context), len(block))
        self.assertEqual(len(sources), 1)

        context, sources = select_context([chunk], effective_budget=len(block) - 1)
        self.assertEqual(context, "")
        self.assertEqual(sources, [])

    def test_skip_oversized_chunk_and_continue_with_later_chunk(self):
        chunks = [
            valid_chunk(0, text="x" * 500),
            valid_chunk(1, text="small"),
        ]

        first_block = format_context_block("S1", chunks[0])
        budget = len(first_block) - 1

        context, sources = select_context(chunks, effective_budget=budget)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["chunk_index"], 1)
        self.assertIn("[S1]", context)

    def test_source_ids_are_stable_and_match_api_sources(self):
        context, sources = select_context(
            [valid_chunk(0), valid_chunk(1)],
            effective_budget=100000,
        )

        self.assertEqual([source["source_id"] for source in sources], ["S1", "S2"])
        self.assertIn("[S1]", context)
        self.assertIn("[S2]", context)
        for source in sources:
            self.assertIn(source["source_id"], context)
            self.assertEqual(source["document_id"], "doc-1")
            self.assertIn("Filename:", context)

    def test_invalid_citation_ids_are_detected(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations("According to [S1] and [S99].", sources)

        self.assertTrue(result["has_citations"])
        self.assertEqual(result["valid_citation_ids"], ["S1"])
        self.assertEqual(result["invalid_citation_ids"], ["S99"])
        self.assertFalse(result["is_valid"])

    def test_answer_without_citations_is_not_invalid(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations("The document is brief.", sources)

        self.assertFalse(result["has_citations"])
        self.assertTrue(result["is_valid"])

    def test_empty_context_and_zero_budget(self):
        context, sources = select_context([], effective_budget=100000)
        self.assertEqual(context, "")
        self.assertEqual(sources, [])

        context, sources = select_context([valid_chunk(0)], effective_budget=0)
        self.assertEqual(context, "")
        self.assertEqual(sources, [])

    def test_environment_budget_is_validated_and_cannot_be_negative(self):
        with patch.dict(os.environ, {
            "COGNEXA_CONTEXT_MAX_CHARS": "100",
            "COGNEXA_CONTEXT_HISTORY_RESERVE_CHARS": "80",
            "COGNEXA_CONTEXT_PROMPT_RESERVE_CHARS": "50",
        }, clear=False):
            from app.services.context_service import get_context_budget
            budget = get_context_budget()

        self.assertEqual(budget["effective_budget"], 0)

        with patch.dict(os.environ, {
            "COGNEXA_CONTEXT_MAX_CHARS": "not-an-int",
            "COGNEXA_CONTEXT_HISTORY_RESERVE_CHARS": "-20",
            "COGNEXA_CONTEXT_PROMPT_RESERVE_CHARS": "invalid",
        }, clear=False):
            from app.services.context_service import get_context_budget
            budget = get_context_budget()

        self.assertGreaterEqual(budget["effective_budget"], 0)

    def test_extract_citation_ids(self):
        self.assertEqual(
            extract_citation_ids("Use [S2] and [S1], not [S2]."),
            ["1", "2"],
        )


class ChatRouteContextTests(unittest.TestCase):

    def test_empty_context_does_not_call_ollama(self):
        from app.routes import chat as chat_module

        fake_session = type("Session", (), {
            "id": "session-1",
            "document_id": "doc-1",
            "title": "New Chat",
            "updated_at": None,
        })()

        fake_query = unittest.mock.Mock()
        fake_query.filter.return_value = fake_query
        fake_query.first.return_value = fake_session

        fake_db = unittest.mock.Mock()
        fake_db.query.return_value = fake_query

        request = ChatRequest(session_id="session-1", question="What is in the PDF?")
        generate_answer = AsyncMock()

        with patch.object(chat_module, "hybrid_search", return_value=[]), \
             patch.object(chat_module, "rerank_chunks", return_value=[]), \
             patch.object(chat_module, "get_chat_history", return_value=[]), \
             patch.object(chat_module, "format_chat_history", return_value="No previous conversation."), \
             patch.object(chat_module, "update_session_title"), \
             patch.object(chat_module, "generate_answer", generate_answer), \
             patch.object(chat_module, "save_message"):
            response = asyncio.run(
                chat_module.chat_with_documents(request, fake_db)
            )

        generate_answer.assert_not_awaited()
        self.assertEqual(response["sources"], [])
        self.assertTrue(response["citation_validation"]["is_valid"])
        self.assertIn("sufficient information", response["answer"])

    def test_ollama_receives_only_selected_context_and_sources_match(self):
        from app.routes import chat as chat_module

        fake_session = type("Session", (), {
            "id": "session-1",
            "document_id": "doc-1",
            "title": "New Chat",
            "updated_at": None,
        })()

        fake_query = unittest.mock.Mock()
        fake_query.filter.return_value = fake_query
        fake_query.first.return_value = fake_session

        fake_db = unittest.mock.Mock()
        fake_db.query.return_value = fake_query

        reranked = [
            valid_chunk(0, text="Selected text", rerank_score=0.95),
            valid_chunk(1, text="  ", rerank_score=0.7),
        ]
        request = ChatRequest(session_id="session-1", question="Summarize.")
        generate_answer = AsyncMock(return_value="According to [S1].")

        with patch.object(chat_module, "hybrid_search", return_value=reranked), \
             patch.object(chat_module, "rerank_chunks", return_value=reranked), \
             patch.object(chat_module, "get_chat_history", return_value=[]), \
             patch.object(chat_module, "format_chat_history", return_value="No previous conversation."), \
             patch.object(chat_module, "update_session_title"), \
             patch.object(chat_module, "generate_answer", generate_answer), \
             patch.object(chat_module, "save_message"):
            response = asyncio.run(
                chat_module.chat_with_documents(request, fake_db)
            )

        self.assertEqual(generate_answer.await_count, 1)
        call = generate_answer.await_args.kwargs
        self.assertIn("[S1]", call["context"])
        self.assertNotIn("  ", call["context"].split("Content:\n", 1)[1])
        self.assertEqual(len(response["sources"]), 1)
        self.assertEqual(response["sources"][0]["source_id"], "S1")
        self.assertIn(response["sources"][0]["source_id"], call["context"])
        self.assertEqual(response["citation_validation"]["invalid_citation_ids"], [])


if __name__ == "__main__":
    unittest.main()
