import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.services.claim_verification import (
    extract_answer_segments,
    verify_answer_claims,
    verify_claim_batch,
)
from evaluation.evaluate_claim_verifier import (
    classification_metrics,
    evaluate_dataset,
    load_claim_dataset,
)


BACKEND_DIR = Path(__file__).resolve().parent


def mocked_ollama(payload):
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"response": json.dumps(payload)},
    )
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(return_value=response)
    return client


class ClaimVerificationTests(unittest.TestCase):

    def test_extracts_answer_segments_and_attaches_only_written_citations(self):
        segments = extract_answer_segments(
            "- Python is listed [S1].\n- Java is listed [S2] and repeated [S2]."
        )

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["text"], "Python is listed [S1].")
        self.assertEqual(segments[0]["cited_source_ids"], ["S1"])
        self.assertEqual(segments[1]["cited_source_ids"], ["S2"])

    def test_extracts_multiple_ids_from_one_citation_bracket(self):
        segments = extract_answer_segments(
            "The claim uses both sources [S1, S2, S6]."
        )

        self.assertEqual(segments[0]["cited_source_ids"], ["S1", "S2", "S6"])

    def test_dataset_is_explicitly_unreviewed_and_balanced(self):
        dataset = load_claim_dataset(
            BACKEND_DIR / "evaluation" / "claim_verification_dataset.json"
        )

        self.assertEqual(dataset["annotation_status"], "assistant_authored_unreviewed")
        self.assertEqual(len(dataset["examples"]), 24)
        labels = [example["expected_verdict"] for example in dataset["examples"]]
        for label in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"):
            self.assertEqual(labels.count(label), 6)

    def test_supported_claim_requires_an_exact_quote(self):
        client = mocked_ollama({
            "results": [{
                "id": "c1",
                "verdict": "SUPPORTED",
                "explanation": "The evidence supports it.",
                "evidence_quotes": [{
                    "source_id": "S1",
                    "quote": "Python and Java",
                }],
            }]
        })
        case = {
            "id": "c1",
            "claim": "Python is listed.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Programming: Python, Java, C"}],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_claim_batch([case], timeout_seconds=1))

        prediction = result["results"][0]
        self.assertEqual(prediction["verdict"], "UNCERTAIN")
        self.assertEqual(prediction["evidence_quotes"], [])
        self.assertIn("downgraded", prediction["explanation"])

    def test_contradiction_and_numeric_mismatch_are_preserved(self):
        quote = "Developed 10+ responsive React.js pages."
        client = mocked_ollama({
            "results": [{
                "id": "c1",
                "verdict": "CONTRADICTED",
                "explanation": "Exactly five conflicts with 10+.",
                "evidence_quotes": [{"source_id": "S1", "quote": quote}],
            }]
        })
        case = {
            "id": "c1",
            "claim": "Exactly five pages were developed.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": quote}],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_claim_batch([case], timeout_seconds=1))

        self.assertEqual(result["results"][0]["verdict"], "CONTRADICTED")

    def test_unsupported_claim_is_not_promoted_by_keyword_overlap(self):
        client = mocked_ollama({
            "results": [{
                "id": "c1",
                "verdict": "UNSUPPORTED",
                "explanation": "The cited excerpt does not state the claim.",
                "evidence_quotes": [],
            }]
        })
        case = {
            "id": "c1",
            "claim": "The resume lists Go.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Programming: Python, Java, C"}],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_claim_batch([case], timeout_seconds=1))

        self.assertEqual(result["results"][0]["verdict"], "UNSUPPORTED")

    def test_missing_or_wrong_source_maps_to_uncertain_without_model_call(self):
        case = {
            "id": "c1",
            "claim": "The internship ended in September.",
            "cited_source_ids": ["S2"],
            "evidence": [{"source_id": "S1", "text": "Programming: Python, Java, C"}],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient"
        ) as client_factory:
            result = asyncio.run(verify_claim_batch([case], timeout_seconds=1))

        client_factory.assert_not_called()
        self.assertEqual(result["results"][0]["verdict"], "UNCERTAIN")
        self.assertFalse(result["results"][0]["model_used"])

    def test_multiple_source_claim_passes_only_cited_chunks(self):
        client = mocked_ollama({
            "results": [{
                "id": "multi",
                "verdict": "SUPPORTED",
                "explanation": "The two clauses are supported.",
                "evidence_quotes": [
                    {"source_id": "S1", "quote": "CGPA: 7.1/10"},
                    {"source_id": "S2", "quote": "binary code composed of zeros and ones"},
                ],
            }]
        })
        case = {
            "id": "multi",
            "claim": "The CGPA is 7.1/10 and digital data is binary.",
            "cited_source_ids": ["S1", "S2"],
            "evidence": [
                {"source_id": "S1", "text": "CGPA: 7.1/10"},
                {"source_id": "S2", "text": "binary code composed of zeros and ones"},
                {"source_id": "S3", "text": "Must not be sent"},
            ],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_claim_batch([case], timeout_seconds=1))

        sent_prompt = client.post.await_args.kwargs["json"]["prompt"]
        self.assertIn("CGPA: 7.1/10", sent_prompt)
        self.assertIn("binary code composed of zeros and ones", sent_prompt)
        self.assertNotIn("Must not be sent", sent_prompt)
        self.assertEqual(result["results"][0]["verdict"], "SUPPORTED")

    def test_answer_verification_preserves_answer_and_separates_partial_claims(self):
        client = mocked_ollama({
            "results": [{
                "id": "segment-1",
                "factual": True,
                "claims": [
                    {
                        "claim": "The CGPA is 7.1/10.",
                        "verdict": "SUPPORTED",
                        "explanation": "The value is stated.",
                        "evidence_quotes": [{
                            "source_id": "S1",
                            "quote": "CGPA: 7.1/10",
                        }],
                    },
                    {
                        "claim": "Diya is 23 years old.",
                        "verdict": "UNCERTAIN",
                        "explanation": "No age is stated.",
                        "evidence_quotes": [],
                    },
                ],
            }]
        })
        answer = "The CGPA is 7.1/10 and Diya is 23 years old [S1]."
        sources = [{
            "source_id": "S1",
            "content": "KLS Gogte Institute of Technology. CGPA: 7.1/10.",
        }]

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(
                verify_answer_claims(answer, sources, timeout_seconds=1)
            )

        self.assertEqual(result["answer"], answer)
        self.assertEqual(len(result["claims"]), 2)
        self.assertEqual(
            [claim["verdict"] for claim in result["claims"]],
            ["SUPPORTED", "UNCERTAIN"],
        )

    def test_answer_claims_without_evidence_cannot_be_supported(self):
        client = mocked_ollama({
            "results": [{
                "id": "segment-1",
                "factual": True,
                "claims": [{
                    "claim": "The user is 23.",
                    "verdict": "UNSUPPORTED",
                    "explanation": "No evidence was supplied.",
                    "evidence_quotes": [],
                }],
            }]
        })

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(
                verify_answer_claims("The user is 23.", [], timeout_seconds=1)
            )

        self.assertEqual(result["claims"][0]["verdict"], "UNCERTAIN")

    def test_timeout_remains_unscored_and_metrics_are_null_when_unmeasured(self):
        example = {
            "id": "timeout-1",
            "scenario": "test",
            "claim": "A claim.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Evidence."}],
            "expected_verdict": "SUPPORTED",
            "explanation": "Label note.",
        }
        dataset = {
            "annotation_status": "assistant_authored_unreviewed",
            "examples": [example],
        }
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "results.json"
            with patch(
                "evaluation.evaluate_claim_verifier.verify_claim_batch",
                new=AsyncMock(side_effect=httpx.ReadTimeout("timed out")),
            ):
                result = asyncio.run(evaluate_dataset(
                    dataset,
                    output_path,
                    model="qwen2.5:3b",
                    timeout_seconds=1,
                    batch_size=1,
                ))

            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result["results"][0]["verification_status"], "timeout")
        self.assertIsNone(result["results"][0]["predicted_verdict"])
        self.assertEqual(result["metrics"]["unscored_examples"], 1)
        self.assertIsNone(result["metrics"]["accuracy"])
        self.assertIsNone(saved["results"][0]["correct"])

    def test_confusion_metrics_and_false_supported_rate(self):
        metrics = classification_metrics([
            {
                "verification_status": "completed",
                "expected_verdict": "SUPPORTED",
                "predicted_verdict": "SUPPORTED",
            },
            {
                "verification_status": "completed",
                "expected_verdict": "UNSUPPORTED",
                "predicted_verdict": "SUPPORTED",
            },
            {
                "verification_status": "completed",
                "expected_verdict": "CONTRADICTED",
                "predicted_verdict": "CONTRADICTED",
            },
            {
                "verification_status": "timeout",
                "expected_verdict": "UNCERTAIN",
                "predicted_verdict": None,
            },
        ])

        self.assertEqual(metrics["accuracy"], 2 / 3)
        self.assertEqual(metrics["false_supported_rate"], 0.5)
        self.assertEqual(metrics["confusion_matrix"]["UNSUPPORTED"]["SUPPORTED"], 1)
        self.assertEqual(metrics["scored_examples"], 3)
        self.assertEqual(metrics["unscored_examples"], 1)


if __name__ == "__main__":
    unittest.main()
