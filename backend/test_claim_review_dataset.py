import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from evaluation.claim_review_dataset import (
    ANNOTATION_SCHEMA_VERSION,
    RESULTS_DIR,
    REVIEW_DATASET_PATH,
    SOURCE_DATASET_PATH,
    append_reviewer_annotation,
    build_reviewed_dataset,
    derive_adjudication_status,
    export_reviewed_dataset,
    load_review_dataset,
    record_adjudication,
    refresh_adjudication_summaries,
    run_annotation_workflow,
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

    def _annotation(
        self,
        claim,
        reviewer_id,
        disposition,
        evidence=None,
        rationale="Reviewed the complete atomic claim against the cited source.",
    ):
        if evidence is None:
            relation = {
                "SUPPORTED": "supports",
                "CONTRADICTED": "contradicts",
            }.get(disposition)
            evidence = [
                copy.deepcopy(item)
                for item in claim["evidence_review"]
                if item["relation"] == relation
            ] if relation else []
        return {
            "annotation_id": f"annotation-{claim['id']}-{reviewer_id}",
            "reviewer_id": reviewer_id,
            "reviewed_at": "2026-11-29T12:00:00+00:00",
            "disposition": disposition,
            "rationale": rationale,
            "evidence": evidence,
        }

    def _add_annotation(
        self,
        review,
        claim_id,
        reviewer_id,
        disposition,
        evidence=None,
        rationale="Reviewed the complete atomic claim against the cited source.",
    ):
        example, claim = self._claim(review, claim_id)
        append_reviewer_annotation(
            claim,
            self._annotation(
                claim,
                reviewer_id,
                disposition,
                evidence=evidence,
                rationale=rationale,
            ),
        )
        refresh_adjudication_summaries(review)
        return example, claim

    def _review_all(self, review, not_applicable_claim_id=None):
        for example in review["examples"]:
            for claim in example["claims"]:
                if claim["id"] == not_applicable_claim_id:
                    disposition = "NOT_APPLICABLE"
                elif claim["expected_verdict"] == "SUPPORTED":
                    disposition = "SUPPORTED"
                elif claim["expected_verdict"] == "CONTRADICTED":
                    disposition = "CONTRADICTED"
                else:
                    disposition = "NOT_ENOUGH_INFORMATION"
                self._add_annotation(
                    review,
                    claim["id"],
                    "fixture-reviewer",
                    disposition,
                )

    def test_all_examples_are_separated_and_pending(self):
        examples = self.review_dataset["examples"]
        source_examples = [
            item for item in examples if item["origin"] == "source_dataset"
        ]
        synthetic = [
            item for item in examples if item["origin"] == "synthetic_challenge"
        ]
        claims = [claim for example in examples for claim in example["claims"]]

        self.assertEqual(len(source_examples), 24)
        self.assertEqual(len(synthetic), 2)
        self.assertEqual(len(claims), 29)
        self.assertEqual(
            self.review_dataset["annotation_schema_version"],
            ANNOTATION_SCHEMA_VERSION,
        )
        self.assertEqual(self.review_dataset["adjudication_status"], "PENDING")
        self.assertTrue(
            all(example["adjudication_status"] == "PENDING" for example in examples)
        )
        self.assertTrue(
            all(claim["adjudication_status"] == "PENDING" for claim in claims)
        )
        self.assertTrue(all(claim["reviewer_annotations"] == [] for claim in claims))
        self.assertTrue(all(claim["adjudication"] is None for claim in claims))
        self.assertFalse(self.review_dataset["human_adjudicated"])
        self.assertEqual(
            validate_review_dataset(self.review_dataset, self.source_dataset), []
        )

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

    def test_all_supported_dispositions_are_recordable_without_ai_promotion(self):
        examples = (
            (
                "supported_direct_python-claim-1",
                "SUPPORTED",
            ),
            (
                "batch10_review_multi_supported_contradicted-claim-2",
                "CONTRADICTED",
            ),
            (
                "uncertain_unknown_source-claim-1",
                "NOT_ENOUGH_INFORMATION",
            ),
            (
                "supported_direct_python-claim-1",
                "NOT_APPLICABLE",
            ),
            (
                "supported_direct_python-claim-1",
                "NEEDS_ADJUDICATION",
            ),
        )
        for claim_id, disposition in examples:
            with self.subTest(disposition=disposition):
                review = self._review_copy()
                _, claim = self._add_annotation(
                    review, claim_id, "reviewer-a", disposition
                )
                self.assertEqual(
                    claim["reviewer_annotations"][0]["disposition"], disposition
                )
                self.assertEqual(
                    validate_review_dataset(review, self.source_dataset), []
                )

    def test_review_packet_contains_provenance_evidence_and_unreviewed_proposal(self):
        example, claim = self._claim(
            self._review_copy(),
            "supported_direct_python-claim-1",
        )
        output = StringIO()
        with redirect_stdout(output):
            from evaluation.claim_review_dataset import _print_claim_packet

            _print_claim_packet(example, claim)
        packet = output.getvalue()
        for expected in (
            "Original answer/claim segment (source_claim)",
            "Atomic claim:",
            "origin: source_dataset",
            "Cited source IDs:",
            "Evidence mapping: mapped",
            "AI-proposed verdict (unreviewed): SUPPORTED",
            "Programming: Python",
        ):
            self.assertIn(expected, packet)

    def test_interactive_workflow_saves_a_separate_copy_and_appends_review(self):
        review = self._review_copy()
        example, claim = self._claim(review, "supported_direct_python-claim-1")
        exact_evidence = json.dumps(claim["evidence_review"])
        answers = [
            "1",
            "The cited resume section explicitly lists Python.",
            exact_evidence,
        ] + [""] * 28
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "review-copy.json"
            with patch("builtins.input", side_effect=answers), redirect_stdout(StringIO()):
                saved = run_annotation_workflow(
                    review,
                    self.source_dataset,
                    "reviewer-actual-id",
                    output_path,
                    review_path=REVIEW_DATASET_PATH,
                    source_path=SOURCE_DATASET_PATH,
                )
            self.assertEqual(saved, 1)
            self.assertTrue(output_path.exists())
            copied = json.loads(output_path.read_text(encoding="utf-8"))
            _, copied_claim = self._claim(copied, claim["id"])
            self.assertEqual(
                copied_claim["reviewer_annotations"][0]["reviewer_id"],
                "reviewer-actual-id",
            )
            self.assertEqual(
                validate_review_dataset(copied, self.source_dataset), []
            )
        self.assertEqual(
            self._claim(self.review_dataset, claim["id"])[1]["reviewer_annotations"],
            [],
        )

    def test_pending_claims_and_empty_workbook_cannot_be_exported(self):
        with self.assertRaisesRegex(ValueError, "pending, disputed"):
            build_reviewed_dataset(self.review_dataset, self.source_dataset)

    def test_missing_rationale_reviewer_identity_and_timestamp_are_invalid(self):
        for field, value, message in (
            ("rationale", "", "non-empty reviewer rationale"),
            ("reviewer_id", "", "reviewer identity"),
            ("reviewed_at", "2026-11-29T12:00:00", "timezone"),
        ):
            with self.subTest(field=field):
                review = self._review_copy()
                _, claim = self._add_annotation(
                    review,
                    "supported_direct_python-claim-1",
                    "reviewer-a",
                    "SUPPORTED",
                )
                claim["reviewer_annotations"][0][field] = value
                errors = validate_review_dataset(review, self.source_dataset)
                self.assertTrue(any(message in error for error in errors))

    def test_supported_and_contradicted_need_exact_matching_evidence(self):
        review = self._review_copy()
        _, claim = self._add_annotation(
            review,
            "supported_direct_python-claim-1",
            "reviewer-a",
            "SUPPORTED",
            evidence=[],
        )
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("needs supports evidence" in error for error in errors))

        claim["reviewer_annotations"][0]["evidence"] = [
            {
                "source_id": "S1",
                "relation": "supports",
                "quote": "not present in the source",
                "note": "The claim appears supported.",
            }
        ]
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("quote is not exact source evidence" in error for error in errors))

    def test_invalid_source_mapping_and_conflicting_evidence_are_rejected(self):
        review = self._review_copy()
        _, claim = self._add_annotation(
            review,
            "supported_direct_python-claim-1",
            "reviewer-a",
            "SUPPORTED",
        )
        claim["reviewer_annotations"][0]["evidence"][0]["source_id"] = "S5"
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("source ID is not cited" in error for error in errors))

        review = self._review_copy()
        _, claim = self._claim(
            review,
            "batch10_review_multi_supported_contradicted-claim-1",
        )
        support = copy.deepcopy(claim["evidence_review"][0])
        conflict = copy.deepcopy(support)
        conflict["relation"] = "contradicts"
        self._add_annotation(
            review,
            claim["id"],
            "reviewer-a",
            "SUPPORTED",
            evidence=[support, conflict],
        )
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("conflicting evidence" in error for error in errors))

    def test_duplicate_annotation_ids_or_same_reviewer_are_rejected(self):
        review = self._review_copy()
        _, claim = self._add_annotation(
            review,
            "supported_direct_python-claim-1",
            "reviewer-a",
            "SUPPORTED",
        )
        with self.assertRaisesRegex(ValueError, "already annotated"):
            append_reviewer_annotation(
                claim,
                self._annotation(claim, "reviewer-a", "SUPPORTED"),
            )

        claim["reviewer_annotations"].append(
            copy.deepcopy(claim["reviewer_annotations"][0])
        )
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("Duplicate reviewer annotation id" in error for error in errors))
        self.assertTrue(any("duplicate annotations from reviewer" in error for error in errors))

    def test_reviewer_disagreement_is_detected_and_blocks_export(self):
        review = self._review_copy()
        claim_id = "supported_direct_python-claim-1"
        self._add_annotation(review, claim_id, "reviewer-a", "SUPPORTED")
        _, claim = self._add_annotation(
            review,
            claim_id,
            "reviewer-b",
            "NOT_ENOUGH_INFORMATION",
        )
        self.assertEqual(claim["adjudication_status"], "DISAGREEMENT")
        self.assertEqual(derive_adjudication_status(claim), "DISAGREEMENT")
        with self.assertRaisesRegex(ValueError, "disputed"):
            build_reviewed_dataset(review, self.source_dataset)

    def test_needs_adjudication_remains_unresolved_until_independent_resolution(self):
        review = self._review_copy()
        claim_id = "supported_direct_python-claim-1"
        _, claim = self._add_annotation(
            review,
            claim_id,
            "reviewer-a",
            "NEEDS_ADJUDICATION",
        )
        self.assertEqual(claim["adjudication_status"], "NEEDS_ADJUDICATION")
        with self.assertRaisesRegex(ValueError, "need adjudication"):
            build_reviewed_dataset(review, self.source_dataset)

        record_adjudication(claim, {"adjudication_id": "first"})
        with self.assertRaisesRegex(ValueError, "cannot be overwritten"):
            record_adjudication(claim, {"adjudication_id": "replacement"})

    def test_independent_adjudication_resolves_without_overwriting_reviews(self):
        review = self._review_copy()
        claim_id = "supported_direct_python-claim-1"
        self._add_annotation(review, claim_id, "reviewer-a", "SUPPORTED")
        _, claim = self._add_annotation(
            review,
            claim_id,
            "reviewer-b",
            "NOT_ENOUGH_INFORMATION",
        )
        original_annotations = copy.deepcopy(claim["reviewer_annotations"])
        record_adjudication(
            claim,
            {
                "adjudication_id": "adjudication-1",
                "adjudicator_id": "independent-adjudicator",
                "adjudicated_at": "2026-11-29T13:00:00+00:00",
                "disposition": "SUPPORTED",
                "rationale": "The exact S1 evidence explicitly lists the skill.",
                "evidence": copy.deepcopy(claim["evidence_review"]),
                "review_annotation_ids": [
                    item["annotation_id"] for item in claim["reviewer_annotations"]
                ],
            },
        )
        refresh_adjudication_summaries(review)
        self.assertEqual(claim["adjudication_status"], "RESOLVED")
        self.assertEqual(claim["reviewer_annotations"], original_annotations)
        self.assertEqual(validate_review_dataset(review, self.source_dataset), [])

    def test_adjudicator_must_be_independent_and_consider_every_annotation(self):
        review = self._review_copy()
        claim_id = "supported_direct_python-claim-1"
        self._add_annotation(review, claim_id, "reviewer-a", "SUPPORTED")
        _, claim = self._add_annotation(
            review,
            claim_id,
            "reviewer-b",
            "NOT_ENOUGH_INFORMATION",
        )
        record_adjudication(
            claim,
            {
                "adjudication_id": "adjudication-1",
                "adjudicator_id": "reviewer-a",
                "adjudicated_at": "2026-11-29T13:00:00+00:00",
                "disposition": "SUPPORTED",
                "rationale": "Independent resolution required.",
                "evidence": copy.deepcopy(claim["evidence_review"]),
                "review_annotation_ids": [
                    claim["reviewer_annotations"][0]["annotation_id"]
                ],
            },
        )
        refresh_adjudication_summaries(review)
        errors = validate_review_dataset(review, self.source_dataset)
        self.assertTrue(any("adjudicator must be independent" in error for error in errors))
        self.assertTrue(any("must cite every reviewer annotation" in error for error in errors))

    def test_export_preserves_provenance_and_excludes_not_applicable_claims(self):
        review = self._review_copy()
        not_applicable_id = "batch10_review_missing_citation-claim-1"
        self._review_all(review, not_applicable_claim_id=not_applicable_id)
        exported = build_reviewed_dataset(review, self.source_dataset)
        self.assertEqual(exported["annotation_schema_version"], 2)
        self.assertTrue(exported["human_adjudicated"])
        self.assertEqual(exported["reviewed_claim_count"], 29)
        self.assertEqual(exported["scoreable_claim_count"], 28)
        self.assertEqual(exported["excluded_not_applicable_count"], 1)
        excluded = exported["excluded_examples"][0]
        self.assertEqual(excluded["claim_id"], not_applicable_id)
        self.assertEqual(excluded["reviewer_disposition"], "NOT_APPLICABLE")
        synthetic = next(
            item
            for item in exported["examples"]
            if item["origin"] == "synthetic_challenge"
        )
        self.assertIsNone(synthetic["source_example_id"])
        self.assertEqual(synthetic["example_id"], "batch10_review_multi_supported_contradicted")
        source = next(
            item
            for item in exported["examples"]
            if item["origin"] == "source_dataset"
        )
        self.assertEqual(source["source_example_id"], source["example_id"])
        self.assertEqual(source["original_answer_segment_source"], "source_claim")
        self.assertTrue(source["source_evidence"])
        self.assertEqual(source["decision_provenance"], "single_reviewer")
        self.assertEqual(source["provisional_labels"]["atomic_expected_verdict"], "SUPPORTED")

        loaded = load_claim_dataset_from_export(exported)
        self.assertTrue(loaded["human_adjudicated"])
        self.assertEqual(len(loaded["examples"]), 28)
        self.assertTrue(classification_metrics([])["annotation_status"] ==
                        "assistant_authored_unreviewed")

    def test_export_refuses_pending_disagreement_historical_and_existing_paths(self):
        with self.assertRaisesRegex(ValueError, "pending, disputed"):
            build_reviewed_dataset(self.review_dataset, self.source_dataset)

        review = self._review_copy()
        self._review_all(review)
        with self.assertRaisesRegex(ValueError, "historical results"):
            export_reviewed_dataset(
                review,
                self.source_dataset,
                RESULTS_DIR / "do-not-write.json",
            )
        with self.assertRaisesRegex(ValueError, "source or review worksheet"):
            export_reviewed_dataset(
                review,
                self.source_dataset,
                SOURCE_DATASET_PATH,
            )
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "already-exists.json"
            output_path.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                export_reviewed_dataset(review, self.source_dataset, output_path)
            self.assertEqual(output_path.read_text(encoding="utf-8"), "preserve")


def load_claim_dataset_from_export(exported):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "adjudicated.json"
        path.write_text(json.dumps(exported), encoding="utf-8")
        return load_claim_dataset(path)


if __name__ == "__main__":
    unittest.main()
