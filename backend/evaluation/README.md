# RAGAS evaluation

The evaluator reuses Cognexa's existing hybrid retrieval, cross-encoder
reranking, context selection, and answer generation. Questions and metrics run
sequentially with one RAGAS worker. The expanded Batch 6 dataset contains 36
document-grounded questions; the full evaluation is not run automatically.

## Requirements and Ollama

Use the backend Python environment in PowerShell:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
```

In another terminal, start Ollama if it is not already running:

```powershell
ollama serve
```

The answer model defaults to `OLLAMA_MODEL` (currently `llama3.2`). Metric
evaluation uses `qwen2.5:3b`; answer relevancy uses
`sentence-transformers/all-MiniLM-L6-v2`. Pull the Ollama models before an
evaluation:

```powershell
ollama pull llama3.2
ollama pull qwen2.5:3b
```

The embedding model downloads and caches on first use. Configure model and URL
overrides in the current PowerShell session if needed:

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "llama3.2"
$env:RAGAS_EVALUATOR_MODEL = "qwen2.5:3b"
$env:RAGAS_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

## Dataset

`dataset.json` is a JSON list. Each item has a stable `id`, natural-language
`question`, `answer_type`, `category`, `category_reason`, `ground_truth`, and
one or more `source_documents` entries. Each source entry records the database
`document_id`, filename, and 1-based source page numbers. The legacy top-level
`document_id` is retained and identifies the first source for compatibility.

Categories and current counts:

| Category | Questions |
| --- | ---: |
| Direct factual | 7 |
| Summary | 4 |
| Multi-chunk | 6 |
| Cross-document | 3 |
| Reasoning | 5 |
| Unanswerable | 5 |
| Specific detail | 6 |

There are 31 answerable questions and 5 unanswerable questions. Answerable
items have a concise reference answer supported by their listed source pages.
Unanswerable items use `"ground_truth": null`; they do not contain a fabricated
answer or a statement-of-absence used as a metric reference.

The source set is the processed one-page `Diya_Turamandi_Concentrix.pdf` resume
and the 40-page `unit12.pdf`. Two processed `unit12.pdf` database records were
identical duplicates; the dataset consistently uses the historical record ID
`f31ec24a-32c8-4a8c-a480-238e56e45ef7` rather than treating the duplicate as
an independent source. Cross-document questions query each listed document
sequentially, then pass the combined candidates through the existing
reranker and context selector.

Ground truths were checked against the processed document chunks and the
referenced page ranges. Questions about absent facts were checked against the
whole relevant document; for example, the Unit 12 text contains no CVE
identifier or CVSS score. The validator checks metadata and page-range
integrity, but human review is still required to establish semantic support
for reference answers.

Validate the dataset against the currently processed document records and
check compatibility with the evaluation runner:

```powershell
python -m evaluation.validate_dataset
```

The validator rejects malformed JSON structures, duplicate or near-duplicate
questions, duplicate IDs, missing metadata, invalid answerability or category
labels, missing answerable references, non-null unanswerable references,
invalid source document/page references, and unanswerable items that do not
exclude reference-based metrics with explicit reasons.

## Evaluation commands

CLI argument parsing and `--help` do not initialize the reranker or embedding
models. Runtime RAG components are imported only after an evaluation dataset
has been loaded and validated.

Run one question using all applicable metrics:

```powershell
python -m evaluation.run_evaluation --question-id skills_list
```

Run one metric for the full dataset, or repeat `--metric` to select several:

```powershell
python -m evaluation.run_evaluation --metric faithfulness
python -m evaluation.run_evaluation --metric faithfulness --metric context_recall
```

Run the full dataset:

```powershell
python -m evaluation.run_evaluation
```

Resume an interrupted run while retaining successful scores and generated
answers:

```powershell
python -m evaluation.run_evaluation --resume
```

`--question-id`, `--metric`, and `--resume` can be combined. A complete
question ID list is available in `dataset.json`. Avoid running concurrent
evaluation processes against the same Ollama instance or results directory.

## Results and historical artifact protection

Batch 6 results default to the separate directory `evaluation/results/batch6/`:

- `generated_responses.json`: answers, retrieval contexts, source IDs, timings,
  errors, and per-metric state.
- `ragas_results.json`: per-question metric scores, execution times,
  exclusions, and errors.
- `evaluation_summary.json`: aggregate scores, question/metric counts, errors,
  and exclusions.

The original four-question results remain in `evaluation/results/` and are not
the default write target for the expanded dataset. The runner rejects the
legacy directory itself as a write target. For another isolated run, pass a
separate directory:

```powershell
python -m evaluation.run_evaluation --question-id skills_list --results-dir evaluation/results/debug
```

Batch 8 citation and grounded-answer evaluation artifacts use
`evaluation/results/batch8/` explicitly:

```powershell
python -m evaluation.run_evaluation --question-id skills_list --results-dir evaluation/results/batch8
```

Or set `RAGAS_RESULTS_DIR` before running. Resume treats finite numeric scores
(including a genuine `0.0`) as successful. Failed and excluded scores remain
null, never zero. Exclusions retain their reasons. A complete `--resume` does
not rewrite result files.

## Batch 9 pilot and checks

`batch9_dataset.json` is a separate seven-question pilot set covering direct
facts, summaries, multi-part and partially answerable questions, unanswerable
questions, multi-document retrieval, and numerical details. It does not modify
the 36-question evaluation dataset. Run it into a Batch 9-only results folder:

```powershell
python -m evaluation.run_evaluation --dataset evaluation/batch9_dataset.json --results-dir evaluation/results/batch9/improved
```

Batch 9 summaries include token-level citation validity, factual-claim
citation coverage, and the citation-fallback rate. `unsupported_claim_rate`
remains null with an explanation until claim-to-cited-chunk entailment can be
measured reliably. Citation validation is structural and does not prove that a
valid source ID entails its associated claim.

Prompt experiments and a local Qwen verifier probe are saved separately under
`evaluation/results/batch9/`. The compact prompt variants omitted citations or
introduced unrelated content; a claim-level JSON prompt timed out. A one-shot
Qwen 2.5 3B probe classified five curated paraphrase, absence, numerical, and
wrong-chunk cases correctly, but that small sample is exploratory, not a
reliable production verifier. The initial Batch 8 baseline attempt also
recorded a citation-repair fallback for `skills_list` and a connection timeout
for `short_summary`; it did not complete RAGAS metrics, so no full seven-item
pilot should be inferred from those artifacts.

## Citation and grounding behavior

The answer prompt requires a citation on each factual sentence, using only
source IDs present in the selected context. It instructs the model to separate
documents, avoid unsupported claims, state missing information, and answer
concisely. When citation validation finds a missing citation or an unknown
source ID, chat and evaluation generation request one corrected answer; they
do not append citations. If that answer still fails ID validation, the
unvalidated draft is replaced with a transparent fallback and the rejected
draft and validation details are retained. Answer generation uses a
deterministic Ollama temperature (`0`) to reduce variation in citation format.

Citation validation reports `valid`, `invalid`, `missing`, or `not_required`,
as well as valid/invalid IDs and factual sentences that lack a valid citation.
Clear abstentions and non-factual conversational responses do not require a
citation. This is a structural check: it verifies citation placement and
that IDs correspond to selected sources, but does not independently prove
that a source semantically entails a cited claim. The prompt and RAGAS
Faithfulness metric provide grounding safeguards, not a formal entailment
guarantee; review cited claims when correctness is critical.

## Metrics and exclusions

- **Faithfulness** measures whether response claims are supported by retrieved
  context.
- **Answer relevancy** measures whether the response addresses the question;
  a noncommittal refusal may score lower.
- **Context precision** measures whether retrieved passages are relevant to
  the ground-truth answer.
- **Context recall** measures how much of the ground-truth answer is covered by
  retrieved passages.

For unanswerable questions, faithfulness and answer relevancy remain enabled:
they do not require a reference answer and can assess the response against its
question and retrieved contexts. Context precision and context recall are
excluded because they require positive reference content. Each exclusion has
an explicit methodological reason in the dataset and result rows. Missing or
excluded metric scores are not treated as zero.

## Configuration and limitations

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAGAS_EVALUATOR_MODEL` | `qwen2.5:3b` | Ollama model used for metric judging |
| `RAGAS_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Answer-relevancy embeddings |
| `RAGAS_REQUEST_TIMEOUT` | `300` seconds | HTTP timeout for RAGAS evaluator model calls |
| `RAGAS_GENERATION_TIMEOUT` | `300` seconds | HTTP timeout for answer generation in evaluation, independent of RAGAS judging |
| `RAGAS_RUN_TIMEOUT_MULTIPLIER` | `2` | Multiplier for the RAGAS metric-operation timeout |
| `RAGAS_RUN_TIMEOUT_GRACE` | `30` seconds | Added to the multiplied metric-operation timeout |
| `RAGAS_MAX_RETRIES` | `2` attempts | Retry attempts for a RAGAS operation |
| `RAGAS_MAX_RETRY_WAIT` | `30` seconds | Maximum retry backoff |
| `RAGAS_NUM_CTX` | `4096` | Ollama evaluator context window |
| `RAGAS_NUM_PREDICT` | `2048` | Maximum evaluator output tokens |
| `RAGAS_KEEP_ALIVE` | `30m` | Evaluator model keep-alive duration |
| `RAGAS_ANSWER_RELEVANCY_STRICTNESS` | `1` | Generated questions per answer for relevancy |
| `CLAIM_VERIFIER_MODEL` | `qwen2.5:3b` | Local Ollama model used only when claim verification is explicitly enabled |
| `CLAIM_VERIFIER_TIMEOUT` | `180` seconds | Hard wall-clock deadline for each local verifier request |

The RAGAS HTTP timeout is per evaluator request, not a whole-evaluation
deadline; RAGAS also uses a per-metric timeout (630 seconds by default).
`RAGAS_GENERATION_TIMEOUT` separately controls answer generation during
evaluation. Normal chat requests retain their 120-second timeout, with a
shorter connection timeout for an unavailable local Ollama service. Keep Ollama
running and avoid concurrent evaluations. Scores depend on the local evaluator
model and can vary by model version. Source references are page-level rather
than chunk-level, and dataset validation cannot replace human fact-checking.

## Batch 10 claim-level verification

`app/services/claim_verification.py` is an evaluation-only local verifier. It
maps each cited `[S#]` to the exact selected `sources[].content` chunk. For a
claim-level benchmark case with no citation or an unmapped citation returns
`UNCERTAIN` without a model call. In answer-level evaluation, the model is
still asked to extract factual claims, but it receives only the mapped cited
chunks; if a claim has no citation or any citation cannot be mapped, its final
verdict is forced to `UNCERTAIN`. Otherwise the configured local Ollama model
judges the claim at temperature zero. The model must return one of
`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`, or `UNCERTAIN`, an explanation,
and (for support or contradiction) an exact evidence quote. Quotes are checked
as substrings of the cited chunk; missing or invalid quotes downgrade
support/contradiction to `UNCERTAIN`. This quote check is an audit guard, not a
semantic entailment proof.

For generated answers, the verifier preserves each sentence and every literal
citation occurrence as a distinct reference ID, including individual IDs
inside a combined bracket. The local model is asked to split compound clauses
into atomic claims, return a verbatim `original_span`, and assign only relevant
citation reference IDs to each claim. The service validates those IDs against
the original sentence, derives the claim's source IDs from the selected
references, and includes only those exact evidence chunks on that claim.
Unsupported mappings, missing citations, and unavailable source IDs become
`UNCERTAIN`; a citation is never copied automatically to every claim in its
sentence. Claim IDs must be present and globally unique, and response fields
and types are validated against a strict JSON shape.

Each segment records whether extraction was marked complete. An incomplete
segment retains the extracted claims and a required explanation, while the
overall extraction status becomes `incomplete`. This is a model self-report,
not independent proof that every factual clause was extracted. Claims retain
their original sentence, exact source span, citation references, source IDs,
and mapped evidence text for audit. The original answer is retained unchanged.
Malformed model output, duplicate or missing IDs, and timeouts remain technical
failures, not semantic verdicts; evaluation result rows preserve the raw model
output when available. This operation is opt-in in the evaluation runner; it
is not called by production chat and does not rewrite user-visible answers.

The verifier cannot prove semantic entailment: an exact quote proves only
that the quoted text occurs in a cited chunk. Claim splitting and citation
assignment are model-generated; strict schema checks prevent invalid
references, but cannot independently prove that a claim is atomic, complete,
or mapped to the uniquely correct citation. Review the saved original spans,
claim-specific references, evidence, and extraction-completeness flags.

`claim_verification_dataset.json` has 24 hand-drafted examples, with six
examples per verdict. Each record contains an ID, scenario, claim, cited source
IDs, exact evidence excerpts, expected verdict, and rationale. **The labels
are assistant-authored and unreviewed**, not human-adjudicated ground truth.
The evaluation runner marks that status in every result and its scores are
provisional. A human must review/correct every label before these measurements
can support a reliability or production-readiness claim. Model predictions are
written separately under `evaluation/results/batch10/`.

Use the backend's Python 3.11 virtual environment for these commands. From
`backend/`, invoke `.\.venv\Scripts\python.exe` explicitly so a global Python
installation is not selected.

Run a short, label-diverse smoke test first:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_claim_verifier `
  --example-id supported_paraphrase_frontend `
  --example-id unsupported_wrong_cited_chunk `
  --example-id contradicted_cgpa `
  --example-id uncertain_exact_ten `
  --batch-size 4 `
  --timeout 180 `
  --output evaluation/results/batch10/verifier-smoke.json
```

Only if latency and smoke-test behavior justify it, evaluate the complete
draft set:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_claim_verifier `
  --batch-size 2 `
  --timeout 180 `
  --output evaluation/results/batch10/claim-verification-full-2026-11-29.json
```

The evaluator reports accuracy, macro precision/recall/F1, per-verdict
precision/recall/F1, a confusion matrix, false-supported rate, predicted
verdict rates, scored/unscored counts, and verification latency. Timed-out or
failed batches retain a null prediction and are excluded from classification
metrics, never converted to an `UNCERTAIN` verdict or a zero score.

The RAGAS runner can additionally verify a small answer-generation run with
`--verify-claims`. This is still evaluation-only and has a separate
`CLAIM_VERIFIER_TIMEOUT`; it does not change chat output:

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation `
  --dataset evaluation/batch9_dataset.json `
  --question-id batch9_direct_digital_encoding `
  --metric faithfulness `
  --results-dir evaluation/results/batch10/end-to-end `
  --verify-claims
```

Batch 10 does not integrate the verifier into production chat unless measured
results justify that change. Even correct predictions on this small,
unreviewed dataset are exploratory. Claim extraction is also model-generated;
the smoke set does not independently measure whether every factual clause was
extracted. Review the labels and extracted claims before relying on any rate.

### Batch 10 run status

The four-example smoke run using `qwen2.5:3b` completed in 138.64 seconds
within the 180-second request timeout. It scored 4/4 against the selected
draft labels (accuracy, macro precision/recall/F1: 1.0; false-supported rate:
0.0; 0 unscored). These figures are **not reliability evidence** because all
four labels remain unreviewed and each class has only one example. The exact
per-example output is in `evaluation/results/batch10/verifier-smoke.json`.

#### Environment and regression results

The existing `backend/.venv` is Python 3.11.9, created from the installed
Python 3.11.9 interpreter. It contains `ragas==0.3.9`,
`langchain-ollama==0.3.10`, `rank-bm25==0.2.2`, and pytest 9.2.0. These match
the project's declared versions (pytest is available in the venv but is not
pinned in `requirements.txt`). The environment passes `pip check`. No package
was installed and no dependency version was changed.

The earlier import failures were caused by running global Python 3.14.6 while
the backend venv was not activated; the dependencies were present in `.venv`.
Use the explicit venv interpreter from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_claim_verification.py test_ragas_evaluation.py test_context_selection.py test_evaluation_dataset.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q app evaluation
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

Final serial validation: **75 passed, 8 subtests passed, 0 failed, 0 skipped,
0 errors** for the complete backend suite. The four requested focused modules
passed with 70 tests and 8 subtests. `compileall`, `pip check`, and
`git diff --check` passed. One earlier attempt ran overlapping pytest
processes; it produced eight failures due to concurrent access to the shared
local `backend/qdrant_data` lock. Affected tests were
`test_answer_generation_failure_does_not_stop_other_questions`,
`test_claim_verifier_timeout_is_recorded_separately`,
`test_context_selection_and_question_alignment`,
`test_empty_context_and_answer_generation_is_handled`,
`test_evaluation_failure_is_preserved_as_null_scores`,
`test_metric_failure_does_not_stop_remaining_metrics`,
`test_resume_of_completed_results_does_not_rewrite_artifacts`, and
`test_resume_preserves_successful_scores_and_retries_only_missing_metric`.
The four-module focused run passed sequentially, followed by the full passing
suite. Avoid concurrent tests that use local Qdrant storage.

#### Complete draft-set evaluation

The full evaluation command was:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_claim_verifier `
  --batch-size 2 `
  --timeout 180 `
  --output evaluation/results/batch10/claim-verification-full-2026-11-29.json
```

The output is
`evaluation/results/batch10/claim-verification-full-2026-11-29.json`.
**All gold labels remain assistant-authored and unreviewed**; the metrics
below are comparisons to provisional labels, not human-grounded performance.

| Metric | Result |
| --- | ---: |
| Accuracy | 0.7273 (16/22 scored) |
| Macro precision | 0.7778 |
| Macro recall | 0.6667 |
| Macro F1 | 0.6000 |
| False-supported rate | 0.1875 (3/16 non-SUPPORTED examples) |
| Scored / unscored | 22 / 2 |
| Timed out | 0 |

| Expected verdict | Precision | Recall | F1 | Scored support |
| --- | ---: | ---: | ---: | ---: |
| SUPPORTED | 0.6667 | 1.0000 | 0.8000 | 6 |
| UNSUPPORTED | 0.6667 | 1.0000 | 0.8000 | 6 |
| CONTRADICTED | 1.0000 | 0.6667 | 0.8000 | 6 |
| UNCERTAIN | null | 0.0000 | 0.0000 | 4 |

Macro precision omits the `UNCERTAIN` class because it had no predictions, so
that class's precision is undefined; its zero F1 is included in macro F1.

Confusion matrix (rows are expected verdicts; columns are predictions):

| Expected \ Predicted | SUPPORTED | UNSUPPORTED | CONTRADICTED | UNCERTAIN |
| --- | ---: | ---: | ---: | ---: |
| SUPPORTED | 6 | 0 | 0 | 0 |
| UNSUPPORTED | 0 | 6 | 0 | 0 |
| CONTRADICTED | 2 | 0 | 4 | 0 |
| UNCERTAIN | 1 | 3 | 0 | 0 |

Two `UNCERTAIN` cases (`uncertain_duration`, `uncertain_unknown_source`)
were marked **failed/unscored**, not relabelled as `UNCERTAIN`, because Ollama
returned duplicate result IDs for that batch. The model predicted no
`UNCERTAIN` verdicts among the scored claims. These errors and the false
supported rate demonstrate that the verifier is not reliable enough for
production use.

Reported total verification time was 2,689.76 seconds (44m 49.76s), with a
mean batch latency of 224.11 seconds. The configured 180-second HTTPX timeout
in this run was an inactivity timeout, not a hard wall-clock deadline; a
completed response could therefore take much longer. This was fixed after the
run by wrapping each request in an absolute deadline and preserving timeout
errors as unscored. A post-fix one-example Ollama probe completed in 46.695
seconds under a 60-second hard deadline; its separate result is
`evaluation/results/batch10/hard-deadline-probe-2026-11-29.json`.

The full 24-case run was not repeated after the deadline fix because its
measured 44m 49.76s cost was not reasonable. The first run's results remain
unchanged and explicitly precede the hard-deadline fix. The original four-case
smoke result also remains preserved in
`evaluation/results/batch10/verifier-smoke.json`.

#### Limitations and close recommendation

The dataset is not human-adjudicated; exact quote matching does not prove
entailment; citation association is segment-level; and claim extraction can
omit or combine factual clauses. The full run also showed poor handling of
`UNCERTAIN` and malformed duplicate-ID output. No answer-generation latency or
Batch 10 RAGAS metric was collected, so there is no comparable Batch 8/10
RAGAS result. Do not integrate this verifier into production chat or describe
it as production-ready. Batch 10.1's environment recovery and tests are
complete, but Batch 10 should remain open pending human review of labels,
atomic-claim extraction assessment, and improved calibrated model outputs.

The full output path now refuses to overwrite an existing result file. Use a
new filename for every new run; historical Batch 8, Batch 9, the smoke run,
and the first full Batch 10 evaluation are preserved.

### Batch 10.2 atomic extraction and citation mapping

The answer verifier now records each citation occurrence separately
(`segment-*-citation-*`), including source IDs inside a combined citation
bracket. Its local model is prompted to split coordinated factual clauses,
provide a verbatim `original_span`, and assign only relevant citation
occurrences to each claim. The service validates unique segment and claim IDs,
the exact response schema, claim spans, and that mapped citation references
exist in the original sentence. It derives source IDs from those references
and attaches only the corresponding evidence chunks. Missing, invalid, or
unclear mappings cannot produce `SUPPORTED`; they are reported as
`UNCERTAIN`. Extraction completeness and its explanation are retained per
segment, along with the unchanged answer and each claim's sentence, span,
references, source IDs, and evidence.

Malformed JSON and schema/ID failures remain failed, unscored records. Their
raw model output is preserved in the evaluation audit record when available.
Timeouts remain separate. The 24 draft labels were not changed, historical
results were not overwritten, and production chat/retrieval were not modified.

Validation from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_claim_verification.py test_ragas_evaluation.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q app evaluation
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The focused verifier/RAGAS run passed **46 tests and 4 subtests**. The serial
full backend suite passed **83 tests and 10 subtests, with 0 failures, skips,
or errors**. `compileall`, `pip check`, and `git diff --check` passed.

A bounded one-sentence/two-claim Qwen 2.5 3B probe was attempted with a
120-second hard deadline. Ollama was reachable, but generation timed out
before a response could be parsed. It is recorded as unscored in
`evaluation/results/batch10/atomic-claim-mapping-probe-2026-11-29.json`.
Therefore the implementation's per-claim mapping behavior is covered by
controlled unit tests, but actual local-model extraction/mapping improvement
has not been demonstrated. The full 24-case evaluation was not rerun.

The human review planned for Batch 10.3 can begin with adjudicating the
assistant-authored, unreviewed dataset labels. Do not treat the timed-out
probe or unit tests as human-grounded reliability evidence. Review model-
generated claim completeness and citation assignments separately when
successful local outputs are available.

### Batch 10.3 human-review worksheet

`claim_verification_review.json` is a separate review worksheet. The original
`claim_verification_dataset.json` remains unchanged. The worksheet reproduces
all 24 source examples and their assistant-authored provisional labels, breaks
compound claims into proposed atomic claims, records source spans and cited
IDs per claim, and includes exact evidence quotes and a rationale. The source
dataset supplied claims rather than generated answers, so its entries set
`original_answer` to null instead of presenting the source claim as a generated
answer. Two additional cases are explicitly marked `synthetic_challenge`; they
cover a sentence with separately cited supported and contradicted claims and
an uncited claim.

The audit recommends 18 of the 24 source examples for direct adjudication.
Five require a reviewer to resolve partial-support or UNSUPPORTED/UNCERTAIN
boundaries; `uncertain_unknown_source` has no supplied S3 evidence and cannot
be adjudicated for claim support from this record. The two synthetic cases are
also ready for review. These are preparation counts, not completed human
reviews. The Batch 10.4 worksheet still has 29/29 claim statuses `PENDING`
and every `reviewer_decision` is null. No labels are human ground truth.

The worksheet validator checks source-record preservation, complete and unique
example/claim IDs, verdict enums, exact claim spans, valid source ID syntax,
claim-to-citation/evidence mapping, exact quote membership, evidence for
proposed support/contradiction, and explicit review status/decision metadata.
These structural checks do not establish that the proposed semantic verdict is
correct. In particular, a quote match is not entailment. For `UNSUPPORTED`,
reviewers should distinguish “not established by the cited evidence” from
“proven false”; use only the IDs attached to a claim and do not treat an
available but uncited chunk as support.

Review instructions:

1. Review every proposed atomic claim against the exact cited evidence and
   source span. Correct the split or citation mapping if it does not preserve
   the original statement.
2. Select one verdict per claim: `SUPPORTED`, `UNSUPPORTED`,
   `CONTRADICTED`, or `UNCERTAIN`. Record a concise rationale and exact
   evidence for support or contradiction. Keep missing or ambiguous evidence
   distinct from a semantic verdict.
3. Resolve the flagged examples explicitly. Do not infer the contents of
   missing source S3, or use uncited S2 to support
   `unsupported_wrong_cited_chunk`.
4. Preserve this pending worksheet. Record actual decisions in a separate
   adjudicated copy, and only then set reviewer identity, review time, review
   status, and approved verdict. Do not mark any record reviewed merely because
   it was prepared or checked by an automated validator.

Validate the worksheet and run its focused tests from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset
.\.venv\Scripts\python.exe -m pytest -q test_claim_review_dataset.py test_claim_verification.py
```

Batch 10.3 validation completed with **40 focused tests and 4 subtests
passed**; the serial backend suite passed **91 tests and 10 subtests**, with
zero failures, skips, or errors. The focused run emitted a non-fatal Qdrant
client destructor warning during Python shutdown after pytest had passed.
`python -m compileall -q app evaluation`, `python -m pip check`, and
`git diff --check` passed. No Ollama evaluation was run for this
review-preparation batch. The worksheet remains pending and is ready for human
review, not human-adjudicated ground truth.

### Batch 10.4 adjudication workflow

The review worksheet now has an explicit `review_status` on each atomic claim
and an aggregate status on its example and dataset. `expected_verdict` is an
assistant-proposed, unreviewed candidate; the original provisional example
label remains separately recorded as `source_provisional_label`. Each claim
also records `original_answer_segment` and where it came from. For the 24
source examples, the source data supplied claims rather than generated
answers, so these segments are from `source_claim`, not invented answers.
Synthetic examples use `challenge_answer`.

Allowed review statuses and their meaning:

| Status | Meaning |
| --- | --- |
| `PENDING` | No reviewer decision has been recorded; `reviewer_decision` must be null. |
| `APPROVED` | Reviewer explicitly accepts the proposed verdict; the decision must state the same valid verdict. |
| `REJECTED` | Reviewer rejects the proposal and records a different, corrected verdict. |
| `NEEDS_DISCUSSION` | Review is ambiguous or disputed; no semantic verdict is assigned. |
| `INSUFFICIENT_EVIDENCE` | The reviewer cannot adjudicate from the supplied evidence; no semantic verdict is assigned. |

`NEEDS_DISCUSSION` and `INSUFFICIENT_EVIDENCE` are review outcomes, not
verdicts. They must not be changed into `UNCERTAIN` automatically. Technical
evaluation failures and timeouts remain only in evaluation result records and
must never be entered as review statuses. The `case_classification` field
separates ambiguous cases, the missing-S3 evidence-mapping issue, ordinary
adjudication candidates, and synthetic challenges.

#### Reviewer procedure

1. Copy the pending worksheet so the prepared baseline stays intact:

   ```powershell
   Copy-Item evaluation\claim_verification_review.json `
     evaluation\claim_verification_review_adjudication.json
   ```

2. Review every claim independently. It is atomic only if it expresses one
   independently checkable proposition. Split coordinated facts, preserve
   negation, numbers, dates, named entities, and qualifiers, and do not drop
   any part of the original segment. If a safe split is unclear, use
   `NEEDS_DISCUSSION`.
3. Use only evidence belonging to the claim's cited source IDs. With multiple
   citations, record each relevant source separately; the combined evidence
   must support the complete claim. Do not use an available but uncited chunk
   to repair a wrong citation.
4. Apply the verdicts consistently:
   - `SUPPORTED`: cited text entails the complete claim, including its scope,
     quantities, dates, and qualifiers.
   - `CONTRADICTED`: cited text directly conflicts with the claim.
   - `UNSUPPORTED`: cited text does not establish the claim; this does not
     prove the claim false elsewhere.
   - `UNCERTAIN`: the cited evidence is partial, ambiguous, or does not settle
     the claim. If no usable evidence was supplied for adjudication, record
     `INSUFFICIENT_EVIDENCE` as the review status instead.
5. To approve, set `review_status` to `APPROVED` and fill `reviewer_decision`
   with `action: "APPROVE"`, the same verdict as `expected_verdict`, reviewer
   identity, timezone-aware ISO 8601 `reviewed_at`, rationale, notes, and exact
   quoted evidence for `SUPPORTED`/`CONTRADICTED`.
6. To reject a proposal, use `REJECTED`, `action: "REJECT"`, and a corrected
   verdict different from `expected_verdict`. For unresolved ambiguity use
   `NEEDS_DISCUSSION` and a null verdict; for evidence that cannot be assessed
   use `INSUFFICIENT_EVIDENCE` and a null verdict. Both require reviewer
   identity, timestamp, rationale, and notes.
7. Keep each example's aggregate `review_status` and the dataset aggregate in
   sync with its claim statuses. The validator rejects stale summaries,
   missing decisions, invalid verdicts, non-existent evidence sources, and
   non-verbatim quotes. It also checks that the original provisional labels
   still match the unchanged source dataset.

Aggregate status gives `PENDING` precedence while any claim is pending,
followed by `NEEDS_DISCUSSION`, `INSUFFICIENT_EVIDENCE`, `REJECTED`, and then
`APPROVED`. A rejected claim means the proposal was not accepted; its corrected
verdict is what the reviewed export evaluates.

An example reviewer decision has this shape:

```json
{
  "action": "APPROVE",
  "verdict": "SUPPORTED",
  "evidence": [
    {
      "source_id": "S1",
      "relation": "supports",
      "quote": "Programming: Python",
      "note": "The cited excerpt explicitly lists Python."
    }
  ],
  "rationale": "The evidence entails the complete atomic claim.",
  "reviewer": "reviewer name or assigned ID",
  "reviewed_at": "2026-11-29T12:00:00+00:00",
  "notes": "Any additional reviewer context."
}
```

#### Validate and export

Run the worksheet validator and focused tests from `backend/`:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json
.\.venv\Scripts\python.exe -m pytest -q test_claim_review_dataset.py test_claim_verification.py
```

Export only after every claim is `APPROVED` or `REJECTED` and has a valid
reviewer decision:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json `
  --export-reviewed evaluation\reviewed_datasets\batch10-claim-verification-adjudicated.json
```

Export refuses pending, discussion, or insufficient-evidence claims; refuses
to overwrite the source or review worksheet; refuses existing output files;
and refuses destinations under `evaluation/results/`. It writes a separate
dataset with each human verdict as `expected_verdict`, preserves original and
atomic provisional labels under `provisional_labels`, and includes reviewer
identity, timestamp, notes, evidence, and review status. The evaluator accepts
this explicit `human_adjudicated` provenance and carries it into metrics and
result metadata; use a new results path for any later run, for example
`evaluation/results/batch10-human-reviewed/`. Draft-label results remain
marked `assistant_authored_unreviewed`.

The current worksheet still has **29/29 claims `PENDING`**. No human decision
was entered and no reviewed dataset was exported. The exporter is structurally
safe, but software validation cannot authenticate that a real human supplied
the reviewer identity or decision. Actual human inspection and sign-off are
still required before a human-adjudicated dataset exists.

Batch 10.4 validation run:

- `.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset` — passed;
  26 examples, 29 claims, all 29 `PENDING`.
- `.\.venv\Scripts\python.exe -m pytest -q test_claim_review_dataset.py test_claim_verification.py`
  — **39 passed, 4 subtests passed**.
- `.\.venv\Scripts\python.exe -m pytest -q` — **98 passed, 10 subtests
  passed**; no failures, skips, or errors. This was the full serial backend
  suite.
- `.\.venv\Scripts\python.exe -m compileall -q app evaluation` — passed.
- `.\.venv\Scripts\python.exe -m pip check` — passed; no broken requirements.
- `git diff --check` — passed.

No Ollama evaluation was run. The review worksheet remains a pending
adjudication aid, not ground truth, and no reviewed dataset was exported.

### Batch 10.5: Human adjudication and ground-truth preparation

The current worksheet uses annotation schema version 2. It contains **24
source examples, 2 separately identified synthetic challenges, and 29
atomic claims**. Every claim exposes its source/challenge segment, atomic
claim text, cited source IDs, evidence mapping, exact available evidence,
assistant-proposed verdict, rationale, and ambiguity notes. AI proposals remain
separate from human annotations.

#### Reviewer dispositions

Each reviewer adds a separate, append-only annotation with a unique annotation
ID, reviewer identity, timezone-aware review timestamp, disposition, rationale,
and zero or more exact evidence records:

| Disposition | Meaning |
| --- | --- |
| `SUPPORTED` | The cited evidence supports the complete atomic claim. Exact supporting evidence is required. |
| `CONTRADICTED` | The cited evidence directly contradicts the claim. Exact contradicting evidence is required. |
| `NOT_ENOUGH_INFORMATION` | The cited evidence does not settle the claim; this maps to verifier label `UNCERTAIN` on export. |
| `NOT_APPLICABLE` | The claim should not be scored by the verifier. It remains in the reviewed export's `excluded_examples`. |
| `NEEDS_ADJUDICATION` | The reviewer cannot resolve ambiguity or conflicting evidence. This blocks export until an independent adjudicator records a final disposition. |

Evidence IDs must belong to the claim's citations, and quotes must match the
provided source text exactly. A missing/unmapped source can be recorded as
`unavailable` without inventing evidence. Conflicting support and contradiction
records require `NEEDS_ADJUDICATION`. A blank annotation is never inferred from
the assistant-proposed verdict.

#### Independent reviews and disagreement resolution

Run the local interactive reviewer from `backend/`. First create a separate
working copy; keep the prepared worksheet unchanged:

```powershell
Copy-Item evaluation\claim_verification_review.json `
  evaluation\claim_verification_review_adjudication.json
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json `
  --annotate --reviewer-id reviewer-1 `
  --output-review evaluation\claim_verification_review_adjudication.json
```

The prompt displays the original segment and provenance, atomic claim, cited
IDs, mapping status, proposal and rationale, evidence text (including any
available-but-uncited evidence, explicitly marked), ambiguity notes, and
existing reviews. It accepts a disposition, required rationale, and a JSON
array of evidence records. Each accepted annotation is saved immediately to
the separate working copy. Entering a blank disposition skips a claim; `q`
quits. Re-run with a different `--reviewer-id` for an independent review.
Duplicate review entries from the same reviewer on one claim are rejected;
existing reviewer annotations are not replaced.

Claim status is derived from annotations:

- `PENDING`: no reviewer annotations.
- `REVIEWED`: one reviewer or unanimous reviewers, with no escalation.
- `DISAGREEMENT`: reviewers supplied different dispositions.
- `NEEDS_ADJUDICATION`: at least one reviewer escalated the claim.
- `RESOLVED`: an independent adjudicator recorded a final decision after a
  disagreement or escalation.

Inspect the disagreement packet and record final decisions with an identity
that differs from all reviewers:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json `
  --adjudicate --adjudicator-id adjudicator-1 `
  --output-review evaluation\claim_verification_review_adjudication.json
```

Adjudication references every reviewer annotation ID and is stored separately;
it never overwrites reviewer decisions. `NEEDS_ADJUDICATION` is not a final
disposition. Decisions should not be manually replaced; retain prior review
records and create a separately versioned worksheet if a correction is
necessary. The tool records the identity and timestamp supplied by the
reviewer, but cannot independently authenticate a person's identity. For
stronger evidence, conduct independent reviews and document reviewer identity
under the project's review policy.

#### Validation and export

Validate and count annotations at any point:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json
.\.venv\Scripts\python.exe -m pytest -q test_claim_review_dataset.py test_claim_verification.py
```

Export to a new path only after every claim has at least one valid annotation
and each disagreement/escalation is explicitly resolved:

```powershell
.\.venv\Scripts\python.exe -m evaluation.claim_review_dataset `
  --review evaluation\claim_verification_review_adjudication.json `
  --export-reviewed evaluation\reviewed_datasets\batch10-human-ground-truth.json
```

The exporter rejects pending claims, unresolved disagreements, escalations,
invalid evidence, and output paths that overwrite source/review files,
existing files, or any `evaluation\results\` artifact. It preserves example
and claim IDs, all source evidence, source-versus-synthetic provenance,
provisional labels, annotation schema version, reviewer annotations, and final
decision provenance. `SUPPORTED` and `CONTRADICTED` map directly to verifier
labels; `NOT_ENOUGH_INFORMATION` maps to `UNCERTAIN`; `NOT_APPLICABLE` is
retained but excluded from scoring. The verifier loader checks the export's
annotation metadata and excludes those not-applicable cases from evaluation.

The original dataset labels remain assistant-authored and unreviewed. Evidence
quote validation proves traceability, not semantic entailment; reviewers must
assess whether each quote supports the complete atomic claim. Current labels
are not a substitute for review of source quality, claim atomicity, or
inter-reviewer agreement.

Batch 10.5 status: **0 genuinely reviewed claims, 29 pending, 0 disagreements,
0 unresolved adjudication cases**. The worksheet has no reviewer annotations
and no human-adjudicated dataset has been exported. Ground-truth export is
therefore **not currently possible**.
