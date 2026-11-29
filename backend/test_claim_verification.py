import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from app.services.claim_verification import (
    ClaimVerificationOutputError,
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


def answer_claim(
    claim_id,
    text,
    original_span,
    citation_reference_ids,
    verdict,
    explanation,
    evidence_quotes=None,
    citation_mapping_status="mapped",
    citation_mapping_explanation="The cited occurrence is relevant to this claim.",
):
    return {
        "id": claim_id,
        "claim": text,
        "original_span": original_span,
        "citation_reference_ids": citation_reference_ids,
        "citation_mapping_status": citation_mapping_status,
        "citation_mapping_explanation": citation_mapping_explanation,
        "verdict": verdict,
        "explanation": explanation,
        "evidence_quotes": evidence_quotes or [],
    }


def answer_segment_response(
    claims,
    factual=True,
    extraction_complete=True,
    extraction_note="",
    segment_id="segment-1",
):
    return {
        "results": [{
            "id": segment_id,
            "factual": factual,
            "extraction_complete": extraction_complete,
            "extraction_note": extraction_note,
            "claims": claims,
        }]
    }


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
        self.assertEqual(
            [reference["source_id"] for reference in segments[0]["citation_references"]],
            ["S1", "S2", "S6"],
        )
        self.assertEqual(
            len({
                reference["reference_id"]
                for reference in segments[0]["citation_references"]
            }),
            3,
        )

    def test_sentence_segmentation_preserves_abbreviations_and_numeric_values(self):
        segments = extract_answer_segments(
            "Dr. Lee lists a CGPA of 7.1/10 and uses React.js [S1]. "
            "The internship ended in September 2025 [S2]."
        )

        self.assertEqual(len(segments), 2)
        self.assertIn("Dr. Lee", segments[0]["text"])
        self.assertIn("7.1/10", segments[0]["text"])
        self.assertIn("React.js", segments[0]["text"])
        self.assertEqual(
            segments[1]["text"],
            "The internship ended in September 2025 [S2].",
        )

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

    def test_invalid_json_and_invalid_verdict_raise_explicit_errors(self):
        case = {
            "id": "c1",
            "claim": "Python is listed.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Programming: Python"}],
        }
        responses = [
            ("not-json", "invalid JSON"),
            (
                json.dumps({"results": [{
                    "id": "c1",
                    "verdict": "MAYBE",
                    "explanation": "No valid label.",
                    "evidence_quotes": [],
                }]}),
                "invalid verdict",
            ),
        ]

        for raw_response, expected_error in responses:
            with self.subTest(expected_error=expected_error):
                client = mocked_ollama({})
                client.post.return_value.json = lambda: {
                    "response": raw_response,
                }
                with patch(
                    "app.services.claim_verification.httpx.AsyncClient",
                    return_value=client,
                ):
                    with self.assertRaisesRegex(ValueError, expected_error):
                        asyncio.run(
                            verify_claim_batch([case], timeout_seconds=1)
                        )

    def test_request_timeout_is_a_hard_wall_clock_deadline(self):
        client = mocked_ollama({})
        response = client.post.return_value

        async def delayed_response(*args, **kwargs):
            await asyncio.sleep(0.05)
            return response

        client.post = AsyncMock(side_effect=delayed_response)
        case = {
            "id": "slow",
            "claim": "Python is listed.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Programming: Python"}],
        }

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            with self.assertRaises(TimeoutError):
                asyncio.run(verify_claim_batch([case], timeout_seconds=0.01))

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
        client = mocked_ollama(answer_segment_response([
            answer_claim(
                "claim-1",
                "The CGPA is 7.1/10.",
                "The CGPA is 7.1/10",
                ["segment-1-citation-1"],
                "SUPPORTED",
                "The value is stated.",
                [{"source_id": "S1", "quote": "CGPA: 7.1/10"}],
            ),
            answer_claim(
                "claim-2",
                "Diya is 23 years old.",
                "Diya is 23 years old",
                ["segment-1-citation-2"],
                "UNCERTAIN",
                "No age is stated.",
            ),
        ]))
        answer = (
            "The CGPA is 7.1/10 [S1], and Diya is 23 years old [S1]."
        )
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
        self.assertEqual(result["extraction_status"], "complete")
        self.assertEqual(
            [claim["verdict"] for claim in result["claims"]],
            ["SUPPORTED", "UNCERTAIN"],
        )
        self.assertEqual(
            [claim["cited_source_ids"] for claim in result["claims"]],
            [["S1"], ["S1"]],
        )
        self.assertEqual(
            result["claims"][0]["citation_references"][0]["reference_id"],
            "segment-1-citation-1",
        )
        self.assertEqual(
            result["claims"][1]["citation_references"][0]["reference_id"],
            "segment-1-citation-2",
        )

    def test_answer_claims_without_evidence_cannot_be_supported(self):
        client = mocked_ollama(answer_segment_response([
            answer_claim(
                "claim-1",
                "The user is 23.",
                "The user is 23",
                [],
                "UNSUPPORTED",
                "No evidence was supplied.",
                citation_mapping_status="uncertain",
                citation_mapping_explanation="No citation was provided.",
            ),
        ]))

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(
                verify_answer_claims("The user is 23.", [], timeout_seconds=1)
            )

        self.assertEqual(result["claims"][0]["verdict"], "UNCERTAIN")

    def test_unknown_answer_citation_forces_uncertain(self):
        client = mocked_ollama(answer_segment_response([
            answer_claim(
                "claim-1",
                "Python is listed.",
                "Python is listed",
                ["segment-1-citation-1"],
                "SUPPORTED",
                "The source appears to support the claim.",
                [{"source_id": "S1", "quote": "Programming: Python"}],
            ),
        ]))

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_answer_claims(
                "Python is listed [S6].",
                [{
                    "source_id": "S1",
                    "content": "Programming: Python",
                }],
                timeout_seconds=1,
            ))

        self.assertEqual(result["claims"][0]["cited_source_ids"], ["S6"])
        self.assertEqual(
            result["claims"][0]["citation_mapping_status"],
            "unavailable_source",
        )
        self.assertEqual(result["claims"][0]["verdict"], "UNCERTAIN")

    def test_compound_sentence_maps_distinct_claims_to_distinct_sources(self):
        response = answer_segment_response([
            answer_claim(
                "claim-cgpa",
                "The CGPA is 7.1/10.",
                "The CGPA is 7.1/10",
                ["segment-1-citation-1"],
                "SUPPORTED",
                "The cited resume states the CGPA.",
                [{"source_id": "S1", "quote": "CGPA: 7.1/10"}],
            ),
            answer_claim(
                "claim-date",
                "The internship ended in October 2025.",
                "the internship ended in October 2025",
                ["segment-1-citation-2"],
                "CONTRADICTED",
                "The cited period ends in September, not October.",
                [{
                    "source_id": "S2",
                    "quote": "July 2025 - September 2025",
                }],
            ),
        ])
        client = mocked_ollama(response)
        answer = (
            "The CGPA is 7.1/10 and the internship ended in October 2025 "
            "[S1, S2]."
        )
        sources = [
            {"source_id": "S1", "content": "CGPA: 7.1/10"},
            {
                "source_id": "S2",
                "content": "Yoraa internship: July 2025 - September 2025",
            },
        ]

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(
                verify_answer_claims(answer, sources, timeout_seconds=1)
            )

        self.assertEqual(
            [claim["verdict"] for claim in result["claims"]],
            ["SUPPORTED", "CONTRADICTED"],
        )
        self.assertEqual(
            [claim["cited_source_ids"] for claim in result["claims"]],
            [["S1"], ["S2"]],
        )
        self.assertEqual(
            [
                [evidence["source_id"] for evidence in claim["evidence"]]
                for claim in result["claims"]
            ],
            [["S1"], ["S2"]],
        )
        self.assertEqual(
            [
                claim["original_sentence"]
                for claim in result["claims"]
            ],
            [answer, answer],
        )

    def test_negation_conflict_is_kept_as_contradicted(self):
        client = mocked_ollama(answer_segment_response([
            answer_claim(
                "claim-negation",
                "The policy allows external access.",
                "The policy allows external access",
                ["segment-1-citation-1"],
                "CONTRADICTED",
                "The policy explicitly disallows it.",
                [{
                    "source_id": "S1",
                    "quote": "The policy does not allow external access.",
                }],
            ),
        ]))

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_answer_claims(
                "The policy allows external access [S1].",
                [{
                    "source_id": "S1",
                    "content": "The policy does not allow external access.",
                }],
                timeout_seconds=1,
            ))

        self.assertEqual(result["claims"][0]["verdict"], "CONTRADICTED")
        self.assertEqual(result["claims"][0]["evidence"][0]["source_id"], "S1")

    def test_uncertain_citation_relationship_cannot_be_supported(self):
        client = mocked_ollama(answer_segment_response([
            answer_claim(
                "claim-uncertain-map",
                "The applicant led the project.",
                "The applicant led the project",
                ["segment-1-citation-1"],
                "SUPPORTED",
                "The source contains the project name.",
                [{"source_id": "S1", "quote": "Project: Cognexa AI"}],
                citation_mapping_status="uncertain",
                citation_mapping_explanation=(
                    "The citation is present but its relation to leadership is unclear."
                ),
            ),
        ]))

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_answer_claims(
                "The applicant led the project [S1].",
                [{"source_id": "S1", "content": "Project: Cognexa AI"}],
                timeout_seconds=1,
            ))

        self.assertEqual(result["claims"][0]["verdict"], "UNCERTAIN")
        self.assertEqual(
            result["claims"][0]["citation_mapping_status"],
            "uncertain",
        )

    def test_incomplete_extraction_is_explicit_and_retains_extracted_claims(self):
        client = mocked_ollama(answer_segment_response(
            claims=[answer_claim(
                "claim-available",
                "The CGPA is 7.1/10.",
                "The CGPA is 7.1/10",
                ["segment-1-citation-1"],
                "SUPPORTED",
                "The value is stated.",
                [{"source_id": "S1", "quote": "CGPA: 7.1/10"}],
            )],
            extraction_complete=False,
            extraction_note=(
                "The second coordinated clause could not be separated confidently."
            ),
        ))

        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            result = asyncio.run(verify_answer_claims(
                "The CGPA is 7.1/10 and the program lasts four years [S1].",
                [{"source_id": "S1", "content": "CGPA: 7.1/10"}],
                timeout_seconds=1,
            ))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["extraction_status"], "incomplete")
        self.assertEqual(len(result["claims"]), 1)
        self.assertFalse(result["segments"][0]["extraction_complete"])
        self.assertIn("second coordinated clause", result["segments"][0]["extraction_note"])

    def test_duplicate_or_missing_claim_ids_fail_with_audit_payload(self):
        valid = answer_claim(
            "claim-1",
            "Python is listed.",
            "Python is listed",
            ["segment-1-citation-1"],
            "SUPPORTED",
            "Python appears in the source.",
            [{"source_id": "S1", "quote": "Programming: Python"}],
        )
        missing_id = dict(valid)
        del missing_id["id"]
        responses = [
            (
                answer_segment_response([valid, dict(valid)]),
                "unique",
            ),
            (
                answer_segment_response([missing_id]),
                "exactly these fields",
            ),
        ]
        for response, expected_error in responses:
            with self.subTest(expected_error=expected_error):
                client = mocked_ollama(response)
                with patch(
                    "app.services.claim_verification.httpx.AsyncClient",
                    return_value=client,
                ):
                    with self.assertRaisesRegex(
                        ClaimVerificationOutputError,
                        expected_error,
                    ) as raised:
                        asyncio.run(verify_answer_claims(
                            "Python is listed [S1].",
                            [{"source_id": "S1", "content": "Programming: Python"}],
                            timeout_seconds=1,
                        ))

                self.assertEqual(
                    raised.exception.audit_record["raw_model_output"],
                    response,
                )

    def test_malformed_answer_verifier_json_preserves_raw_output(self):
        client = mocked_ollama({})
        client.post.return_value.json = lambda: {"response": "{not-json"}
        with patch(
            "app.services.claim_verification.httpx.AsyncClient",
            return_value=client,
        ):
            with self.assertRaisesRegex(
                ClaimVerificationOutputError,
                "invalid JSON",
            ) as raised:
                asyncio.run(verify_answer_claims(
                    "Python is listed [S1].",
                    [{"source_id": "S1", "content": "Programming: Python"}],
                    timeout_seconds=1,
                ))

        self.assertEqual(
            raised.exception.audit_record["raw_model_output"],
            "{not-json",
        )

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
                new=AsyncMock(side_effect=TimeoutError("timed out")),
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

    def test_failed_evaluation_preserves_structured_model_output_for_audit(self):
        example = {
            "id": "invalid-output",
            "scenario": "test",
            "claim": "A claim.",
            "cited_source_ids": ["S1"],
            "evidence": [{"source_id": "S1", "text": "Evidence."}],
            "expected_verdict": "SUPPORTED",
            "explanation": "Draft note.",
        }
        dataset = {
            "annotation_status": "assistant_authored_unreviewed",
            "examples": [example],
        }
        model_output = {"results": [{"id": "duplicate"}]}
        error = ClaimVerificationOutputError(
            "Verifier result IDs must be unique strings",
            raw_model_output=model_output,
        )
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "failed-results.json"
            with patch(
                "evaluation.evaluate_claim_verifier.verify_claim_batch",
                new=AsyncMock(side_effect=error),
            ):
                result = asyncio.run(evaluate_dataset(
                    dataset,
                    output_path,
                    model="qwen2.5:3b",
                    timeout_seconds=1,
                    batch_size=1,
                ))

            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result["metrics"]["unscored_examples"], 1)
        self.assertEqual(result["results"][0]["verification_status"], "failed")
        self.assertIsNone(result["results"][0]["predicted_verdict"])
        self.assertEqual(
            saved["results"][0]["error_audit"]["raw_model_output"],
            model_output,
        )

    def test_evaluator_refuses_to_overwrite_an_existing_result(self):
        example = {
            "id": "safe-write",
            "scenario": "test",
            "claim": "A claim.",
            "cited_source_ids": [],
            "evidence": [],
            "expected_verdict": "UNCERTAIN",
            "explanation": "No cited evidence.",
        }
        dataset = {
            "annotation_status": "assistant_authored_unreviewed",
            "examples": [example],
        }
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "existing.json"
            original = '{"preserve":true}'
            output_path.write_text(original, encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                asyncio.run(evaluate_dataset(
                    dataset,
                    output_path,
                    model="qwen2.5:3b",
                    timeout_seconds=1,
                    batch_size=1,
                ))

            self.assertEqual(output_path.read_text(encoding="utf-8"), original)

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
