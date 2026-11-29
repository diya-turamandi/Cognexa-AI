import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

from app.schemas.chat import ChatRequest
from app.services.llm_service import (
    generate_answer_with_citation_validation as generate_grounded_answer,
)
from app.services.context_service import (
    extract_citation_ids,
    format_context_block,
    retain_validly_cited_sentences,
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

        self.assertIn("[S1]", block)
        self.assertIn("Filename:", block)
        self.assertIn("Page:", block)
        self.assertNotIn("rerank_score", block)
        self.assertNotIn("document_id:", block)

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

    def test_factual_answer_without_citations_is_missing(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations("The document is brief.", sources)

        self.assertFalse(result["has_citations"])
        self.assertEqual(result["status"], "missing")
        self.assertTrue(result["citation_required"])
        self.assertTrue(result["missing_citations"])
        self.assertFalse(result["is_valid"])

    def test_citation_metrics_measure_syntax_and_claim_coverage(self):
        _, sources = select_context(
            [valid_chunk(0), valid_chunk(1)],
            effective_budget=100000,
        )

        result = validate_answer_citations(
            "Python is listed [S1]. Java is listed [S99].",
            sources,
        )

        self.assertEqual(result["citation_count"], 2)
        self.assertEqual(result["valid_citation_count"], 1)
        self.assertEqual(result["citation_validity"], 0.5)
        self.assertEqual(result["factual_claim_count"], 2)
        self.assertEqual(result["cited_claim_count"], 1)
        self.assertEqual(result["citation_coverage"], 0.5)
        self.assertEqual(
            result["semantic_verification"]["status"],
            "not_performed",
        )

    def test_non_factual_answer_heading_does_not_require_a_citation(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)

        result = validate_answer_citations(
            "Here are the skills stated in the resume:\n- Python [S1]",
            sources,
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["uncited_claims"], [])

    def test_multiple_and_repeated_valid_citations_are_accepted(self):
        _, sources = select_context(
            [valid_chunk(0), valid_chunk(1)],
            effective_budget=100000,
        )
        result = validate_answer_citations(
            "Python is listed [S1]. Java is listed [S2] and confirmed [S2].",
            sources,
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["valid_citation_ids"], ["S1", "S2"])
        self.assertEqual(result["invalid_citation_ids"], [])
        self.assertTrue(result["is_valid"])

    def test_each_factual_sentence_requires_a_citation(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations(
            "Python is listed [S1]. Java is also listed.",
            sources,
        )

        self.assertEqual(result["status"], "missing")
        self.assertTrue(result["missing_citations"])
        self.assertEqual(result["uncited_claims"], ["Java is also listed."])

    def test_unanswerable_and_non_factual_answers_need_no_citations(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        for answer in (
            "I couldn't find the requested date in the uploaded documents.",
            "I couldn't provide a sufficiently cited answer from the selected document context.",
            "The weather in Belagavi is not provided in the document context.",
            "The document context does not mention the current weather in Belagavi.",
            "[Not Provided]",
            "You're welcome.",
        ):
            with self.subTest(answer=answer):
                result = validate_answer_citations(answer, sources)
                self.assertEqual(result["status"], "not_required")
                self.assertFalse(result["citation_required"])
                self.assertTrue(result["is_valid"])

    def test_malformed_and_unknown_citations_are_invalid(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations(
            "The document lists this fact [S1]. Another fact [S99].",
            sources,
        )

        self.assertEqual(result["status"], "invalid")
        self.assertEqual(result["invalid_citation_ids"], ["S99"])
        self.assertFalse(result["is_valid"])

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

    def test_partial_fallback_retains_only_segments_with_allowed_citations(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        answer = (
            "Here are the skills:\n"
            "- Python [S1]\n"
            "- Java\n"
            "- Go [S99]"
        )

        retained = retain_validly_cited_sentences(answer, sources)

        self.assertEqual(retained, "- Python [S1]")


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
             patch.object(
                 chat_module,
                 "generate_answer_with_citation_validation",
                 generate_answer,
             ), \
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
        generate_answer = AsyncMock(return_value=(
            "According to [S1].",
            {
                "status": "valid",
                "is_valid": True,
                "invalid_citation_ids": [],
            },
        ))

        with patch.object(chat_module, "hybrid_search", return_value=reranked), \
             patch.object(chat_module, "rerank_chunks", return_value=reranked), \
             patch.object(chat_module, "get_chat_history", return_value=[]), \
             patch.object(chat_module, "format_chat_history", return_value="No previous conversation."), \
             patch.object(chat_module, "update_session_title"), \
             patch.object(
                 chat_module,
                 "generate_answer_with_citation_validation",
                 generate_answer,
             ), \
             patch.object(chat_module, "save_message"):
            response = asyncio.run(
                chat_module.chat_with_documents(request, fake_db)
            )

        self.assertEqual(response["citation_validation"]["status"], "valid")
        call = generate_answer.await_args.kwargs
        self.assertIn("[S1]", call["context"])
        self.assertNotIn("  ", call["context"].split("Content:\n", 1)[1])
        self.assertEqual(len(response["sources"]), 1)
        self.assertEqual(response["sources"][0]["source_id"], "S1")
        self.assertIn(response["sources"][0]["source_id"], call["context"])
        self.assertEqual(response["citation_validation"]["invalid_citation_ids"], [])

    def test_missing_citation_is_retried_without_appending_a_citation(self):
        generate_answer = AsyncMock(
            side_effect=["Python is listed.", "Python is listed [S1]."]
        )

        with patch(
            "app.services.llm_service.generate_answer",
            new=generate_answer,
        ):
            answer, validation = asyncio.run(
                generate_grounded_answer(
                    question="List the skill.",
                    context="[S1]\nPython",
                    history="No previous conversation.",
                    selected_source_ids=["S1"],
                )
            )

        self.assertEqual(generate_answer.await_count, 2)
        self.assertEqual(
            generate_answer.await_args.kwargs["previous_answer"],
            "Python is listed.",
        )
        self.assertIn("citation_feedback", generate_answer.await_args.kwargs)
        self.assertIn(
            "Python is listed.",
            generate_answer.await_args.kwargs["citation_feedback"],
        )
        self.assertEqual(answer, "Python is listed [S1].")
        self.assertEqual(validation["status"], "valid")

    def test_invalid_retry_returns_safe_fallback_and_records_rejection(self):
        generate_answer = AsyncMock(
            side_effect=[
                "Python is listed [S99].",
                "Python is listed [S99].",
            ]
        )

        with patch(
            "app.services.llm_service.generate_answer",
            new=generate_answer,
        ):
            answer, validation = asyncio.run(
                generate_grounded_answer(
                    question="List the skill.",
                    context="[S1]\nPython",
                    history="No previous conversation.",
                    selected_source_ids=["S1"],
                )
            )

        self.assertEqual(generate_answer.await_count, 2)
        self.assertIn("couldn't provide a sufficiently cited answer", answer)
        self.assertEqual(validation["generation_status"], "citation_retry_failed")
        self.assertEqual(
            validation["rejected_answer_validation"]["status"],
            "invalid",
        )
        self.assertEqual(validation["rejected_answer"], "Python is listed [S99].")

    def test_failed_retry_preserves_validly_cited_claims(self):
        rejected_answer = (
            "Here are the skills:\n"
            "- Python [S1]\n"
            "- Java"
        )
        generate_answer = AsyncMock(
            side_effect=[rejected_answer, rejected_answer]
        )

        with patch(
            "app.services.llm_service.generate_answer",
            new=generate_answer,
        ):
            answer, validation = asyncio.run(
                generate_grounded_answer(
                    question="List the skills.",
                    context="[S1]\nPython and Java",
                    history="No previous conversation.",
                    selected_source_ids=["S1"],
                )
            )

        self.assertIn("- Python [S1]", answer)
        self.assertNotIn("- Java", answer)
        self.assertIn("couldn't provide a cited response for every", answer)
        self.assertEqual(validation["generation_status"], "citation_retry_partial")
        self.assertEqual(validation["status"], "valid")
        self.assertEqual(validation["citation_coverage"], 1.0)
        self.assertEqual(validation["rejected_answer"], rejected_answer)

    def test_partially_answerable_response_must_cite_supported_part(self):
        _, sources = select_context([valid_chunk(0)], effective_budget=100000)
        result = validate_answer_citations(
            "Python is listed [S1]. The document does not provide the requested date.",
            sources,
        )

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["uncited_claims"], [])


if __name__ == "__main__":
    unittest.main()
