import unittest

from rag.vector_store import deduplicate_chunks, validate_chunk
from rag.hybrid_search import reciprocal_rank_fusion


class RetrievalFilteringTests(unittest.TestCase):

    def test_validate_chunk_rejects_invalid_chunks(self):
        invalid_chunks = [
            None,
            [],
            {},
            {"document_id": "", "chunk_index": 0, "text": "valid text"},
            {"document_id": "doc-1", "chunk_index": None, "text": "valid text"},
            {"document_id": "doc-1", "chunk_index": "bad", "text": "valid text"},
            {"document_id": "doc-1", "chunk_index": 0, "text": ""},
            {"document_id": "doc-1", "chunk_index": 0, "text": "   "},
            {"document_id": "doc-1", "chunk_index": 0},
        ]

        for chunk in invalid_chunks:
            self.assertIsNone(validate_chunk(chunk))

    def test_validate_chunk_accepts_and_normalizes_identity(self):
        chunk = validate_chunk({
            "document_id": " doc-1 ",
            "chunk_index": "3",
            "text": "  valid text  ",
            "filename": "test.pdf",
            "page": 2,
        })

        self.assertIsNotNone(chunk)
        self.assertEqual(chunk["document_id"], "doc-1")
        self.assertEqual(chunk["chunk_index"], 3)
        self.assertEqual(chunk["text"], "  valid text  ")
        self.assertEqual(chunk["filename"], "test.pdf")
        self.assertEqual(chunk["page"], 2)

    def test_deduplicate_chunks_uses_document_and_chunk_index(self):
        chunks = [
            {"document_id": "doc-1", "chunk_index": 0, "text": "first", "score": 0.2},
            {"document_id": "doc-1", "chunk_index": "0", "text": "duplicate", "score": 0.8},
            {"document_id": "doc-1", "chunk_index": 1, "text": "second", "score": 0.5},
            {"document_id": "", "chunk_index": 2, "text": "invalid", "score": 1.0},
        ]

        unique = deduplicate_chunks(chunks, score_field="score")

        self.assertEqual(len(unique), 2)
        chunk_by_index = {chunk["chunk_index"]: chunk for chunk in unique}
        self.assertEqual(chunk_by_index[0]["text"], "duplicate")
        self.assertEqual(chunk_by_index[0]["score"], 0.8)

    def test_whitespace_and_missing_text_are_removed(self):
        chunks = [
            {"document_id": "doc-1", "chunk_index": 0, "text": "valid"},
            {"document_id": "doc-1", "chunk_index": 1, "text": "\n\t"},
            {"document_id": "doc-1", "chunk_index": 2},
        ]

        unique = deduplicate_chunks(chunks)

        self.assertEqual(len(unique), 1)
        self.assertEqual(unique[0]["chunk_index"], 0)

    def test_rrf_keeps_formula_and_duplicate_scores_do_not_accumulate(self):
        vector_results = [
            {
                "document_id": "doc-1",
                "chunk_index": 0,
                "text": "same candidate",
                "score": 0.3,
            },
            {
                "document_id": "doc-1",
                "chunk_index": "0",
                "text": "same candidate",
                "score": 0.9,
            },
        ]
        keyword_results = [
            {
                "document_id": "doc-1",
                "chunk_index": 0,
                "text": "same candidate",
                "bm25_score": 4.0,
            },
        ]

        fused = reciprocal_rank_fusion(
            vector_results,
            keyword_results,
            limit=5,
            rrf_k=60,
        )

        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0]["rrf_score"], 2 / 61)
        self.assertEqual(fused[0]["vector_score"], 0.9)
        self.assertEqual(fused[0]["bm25_score"], 4.0)


if __name__ == "__main__":
    unittest.main()
