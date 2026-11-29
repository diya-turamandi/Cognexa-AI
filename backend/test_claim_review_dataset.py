import copy
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.claim_review_dataset import (
    RESULTS_DIR,
    SOURCE_DATASET_PATH,
    build_reviewed_dataset,
    export_reviewed_dataset,
    load_review_dataset,
    refresh_review_status_summaries,
    validate_review_dataset,
)
from evaluation.evaluate_claim_verifier import (
    classification_metrics,
    load_claim_dataset,
)


class ClaimReviewDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with SOURCE_DATASET_PATH.open(encoding="utf-8") as file:
            cls.source_dataset = json.load(file)
        cls.review_dataset, _ = load_review_dataset()

    def _review_copy(self):
        return copy.deepcopy(self.review_dataset)

    def _claim(self, review, claim_id):
        for example in review["examples"]:
            for claim in example["claims"]:
                if claim["id"] == claim_id:
                    return example, claim
        self.fail(f"Claim not found: {claim_id}")

    def _set_decision(
        self,
        review,
        claim_id,
        status,
        verdict=None,
        evidence=None,
    ):
        example, claim = self._claim(review, claim_id)
        action = {
            "APPROVED": "APPROVE",
            "REJECTED": "REJECT",
            "NEEDS_DISCUSSION": "NEEDS_DISCUSSION",
            "INSUFFICIENT_EVIDENCE": "INSUFFICIENT_EVIDENCE",
        }[status]
        if evidence is None:
            required_relation = {
                "SUPPORTED": "supports",
                "CONTRADICTED": "contradicts",
            }.get(verdict)
            evidence = [
                copy.deepcopy(item)
                for item in claim["evidence_review"]
                if item["relation"] == required_relation
            ] if required_relation else []
        claim["review_status"] = status
        claim["reviewer_decision"] = {
            "action": action,
            "verdict": verdict,
            "evidence": evidence,
            "rationale": "Reviewed against the exact cited passage.",
            "reviewer": "reviewer@example.test",
            "reviewed_at": "2026-11-29T12:00:00+00:00",
            "notes": "Decision entered by the test fixture only.",
        }
        refresh_review_status_summaries(review)
        return example, claim

    def test_all_26_examples_and_29_claims_are_pending(self):
        examples = self.review_dataset["examples"]
        source_examples = [
            item for item in examples if item["origin"] == "source_dataset"
        ]
        synthetic_examples = [
            item for item in examples if item["origin"] == "synthetic_challenge"
        ]
        claims = [claim for example in examples for claim in example["claims"]]

        self.assertEqual(len(source_examples), 24)
        self.assertEqual(len(synthetic_examples), 2)
        self.assertEqual(len(claims), 29)
        self.assertEqual(self.review_dataset["review_status"], "PENDING")
        self.assertTrue(all(example["review_status"] == "PENDING" for example in examples))
        self.assertTrue(all(claim["review_status"] == "PENDING" for claim in claims))
        self.assertTrue(all(claim["reviewer_decision"] is None for claim in claims))
        self.assertFalse(self.review_dataset["human_adjudicated"])
        self.assertEqual(validate_review_dataset(self.review_dataset, self.source_dataset), [])

    def test_example_and_claim_ids_must_be_unique(self):
        review = self._review_copy()
        review["examples"][1]["id"] = review["examples"][0]["id"]
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("Duplicate review example id" in error for error in errors))

        review = self._review_copy()
        review["examples"][1]["claims"][0]["id"] = (
            review["examples"][0]["claims"][0]["id"]
        )
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("Duplicate review claim id" in error for error in errors))

    def test_expected_verdict_is_provisional_and_separate_from_source_label(self):
        review = self._review_copy()
        example, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "APPROVED",
            "SUPPORTED",
        )

        source_example = next(
            item
            for item in self.source_dataset["examples"]
            if item["id"] == example["source_example_id"]
        )
        self.assertEqual(example["source_provisional_label"]["verdict"], "SUPPORTED")
        self.assertEqual(claim["expected_verdict"], "SUPPORTED")
        self.assertEqual(source_example["expected_verdict"], "SUPPORTED")
        self.assertEqual(validate_review_dataset(review, self.source_dataset), [])

        claim["expected_verdict"] = "UNSUPPORTED"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("expected verdict" in error for error in errors))
        self.assertEqual(
            example["source_provisional_label"]["verdict"],
            source_example["expected_verdict"],
        )

    def test_explicit_approval_requires_valid_verdict_and_matching_proposal(self):
        review = self._review_copy()
        _, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "APPROVED",
            "SUPPORTED",
        )
        self.assertEqual(validate_review_dataset(review, self.source_dataset), [])

        claim["reviewer_decision"]["verdict"] = "MAYBE"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("valid verdict" in error for error in errors))

        claim["reviewer_decision"]["verdict"] = "UNSUPPORTED"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("approved verdict must match" in error for error in errors))

    def test_rejection_requires_an_explicit_corrected_verdict(self):
        review = self._review_copy()
        _, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "REJECTED",
            "UNSUPPORTED",
        )
        self.assertEqual(validate_review_dataset(review, self.source_dataset), [])

        claim["reviewer_decision"]["verdict"] = "SUPPORTED"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("rejected decision must correct" in error for error in errors))

    def test_ambiguous_and_insufficient_evidence_are_not_semantic_verdicts(self):
        review = self._review_copy()
        _, discussion_claim = self._set_decision(
            review,
            "uncertain_exact_ten-claim-1",
            "NEEDS_DISCUSSION",
        )
        _, insufficient_claim = self._set_decision(
            review,
            "uncertain_unknown_source-claim-1",
            "INSUFFICIENT_EVIDENCE",
        )
        self.assertEqual(validate_review_dataset(review, self.source_dataset), [])

        discussion_claim["reviewer_decision"]["verdict"] = "UNCERTAIN"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("must not set a semantic verdict" in error for error in errors))
        discussion_claim["reviewer_decision"]["verdict"] = None

        insufficient_claim["reviewer_decision"]["verdict"] = "UNCERTAIN"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("must not set a semantic verdict" in error for error in errors))

    def test_missing_reviewer_decision_is_rejected(self):
        review = self._review_copy()
        _, claim = self._claim(review, "supported_direct_python-claim-1")
        claim["review_status"] = "APPROVED"
        refresh_review_status_summaries(review)

        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("requires an explicit reviewer_decision" in error for error in errors))

    def test_approved_supported_claim_requires_evidence(self):
        review = self._review_copy()
        _, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "APPROVED",
            "SUPPORTED",
            evidence=[],
        )

        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("needs supports evidence" in error for error in errors))

    def test_reviewer_evidence_source_and_quote_must_be_exact(self):
        for changed_evidence, expected_error in (
            (
                [{"source_id": "S6", "relation": "supports", "quote": "Python", "note": "n"}],
                "invalid source ID",
            ),
            (
                [{"source_id": "S1", "relation": "supports", "quote": "not present", "note": "n"}],
                "quote is not exact source evidence",
            ),
        ):
            review = self._review_copy()
            self._set_decision(
                review,
                "supported_direct_python-claim-1",
                "APPROVED",
                "SUPPORTED",
                evidence=changed_evidence,
            )
            errors = validate_review_dataset(review, self.source_dataset)
            self.assertTrue(any(expected_error in error for error in errors))

    def test_review_status_and_reviewer_action_must_match(self):
        review = self._review_copy()
        _, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "APPROVED",
            "SUPPORTED",
        )
        claim["reviewer_decision"]["action"] = "REJECT"

        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("reviewer action must be APPROVE" in error for error in errors))

    def test_non_pending_decision_requires_reviewer_notes(self):
        review = self._review_copy()
        _, claim = self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "APPROVED",
            "SUPPORTED",
        )
        claim["reviewer_decision"]["notes"] = ""

        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("non-empty notes" in error for error in errors))

    def test_export_refuses_pending_and_unresolved_claims(self):
        with self.assertRaisesRegex(ValueError, "pending or unresolved"):
            build_reviewed_dataset(self.review_dataset, self.source_dataset)

        review = self._review_copy()
        self._set_decision(
            review,
            "supported_direct_python-claim-1",
            "INSUFFICIENT_EVIDENCE",
        )
        with self.assertRaisesRegex(ValueError, "pending or unresolved"):
            build_reviewed_dataset(review, self.source_dataset)

    def _approve_all_claims_for_export_fixture(self, review):
        for example in review["examples"]:
            for claim in example["claims"]:
                self._set_decision(
                    review,
                    claim["id"],
                    "APPROVED",
                    claim["expected_verdict"],
                )

    def test_resolved_export_is_separate_and_retains_provisional_labels(self):
        review = self._review_copy()
        self._approve_all_claims_for_export_fixture(review)
        exported = build_reviewed_dataset(review, self.source_dataset)

        self.assertTrue(exported["human_adjudicated"])
        self.assertEqual(exported["annotation_status"], "human_adjudicated")
        self.assertEqual(len(exported["examples"]), 29)
        self.assertTrue(
            all(item["review_status"] == "APPROVED" for item in exported["examples"])
        )
        self.assertEqual(
            exported["examples"][0]["provisional_labels"]["source_example_verdict"],
            "SUPPORTED",
        )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "adjudicated.json"
            written_path = export_reviewed_dataset(
                review,
                self.source_dataset,
                output_path,
            )
            self.assertEqual(written_path, output_path.resolve())
            disk_export = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_export, exported)

    def test_exported_adjudicated_dataset_is_accepted_with_provenance(self):
        review = self._review_copy()
        self._approve_all_claims_for_export_fixture(review)
        exported = build_reviewed_dataset(review, self.source_dataset)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adjudicated.json"
            path.write_text(json.dumps(exported), encoding="utf-8")
            loaded = load_claim_dataset(path)

        self.assertEqual(loaded["annotation_status"], "human_adjudicated")
        self.assertTrue(loaded["human_adjudicated"])
        self.assertEqual(len(loaded["examples"]), 29)
        self.assertFalse(classification_metrics([])["is_human_adjudicated"])
        self.assertTrue(
            classification_metrics(
                [],
                annotation_status="human_adjudicated",
            )["is_human_adjudicated"]
        )

        exported["human_adjudicated"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(exported), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicit provenance"):
                load_claim_dataset(path)

    def test_export_refuses_historical_results_and_existing_files(self):
        review = self._review_copy()
        self._approve_all_claims_for_export_fixture(review)
        with self.assertRaisesRegex(ValueError, "historical results"):
            export_reviewed_dataset(
                review,
                self.source_dataset,
                RESULTS_DIR / "do-not-write.json",
            )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "existing.json"
            output_path.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                export_reviewed_dataset(
                    review,
                    self.source_dataset,
                    output_path,
                )
            self.assertEqual(output_path.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
