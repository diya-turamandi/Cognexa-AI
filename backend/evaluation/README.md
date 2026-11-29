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
| `CLAIM_VERIFIER_TIMEOUT` | `180` seconds | Per-request timeout for the separate claim verifier |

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

For generated answers, the verifier first segments the answer and associates
each segment with its literal citation IDs. The local model then attempts to
split segments into atomic claims and judge each against only its cited
evidence. The original answer is retained unchanged beside the verification
record. This operation is opt-in in the evaluation runner; it is not called by
production chat and does not rewrite user-visible answers.

`claim_verification_dataset.json` has 24 hand-drafted examples, with six
examples per verdict. Each record contains an ID, scenario, claim, cited source
IDs, exact evidence excerpts, expected verdict, and rationale. **The labels
are assistant-authored and unreviewed**, not human-adjudicated ground truth.
The evaluation runner marks that status in every result and its scores are
provisional. A human must review/correct every label before these measurements
can support a reliability or production-readiness claim. Model predictions are
written separately under `evaluation/results/batch10/`.

Run a short, label-diverse smoke test first:

```powershell
python -m evaluation.evaluate_claim_verifier `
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
python -m evaluation.evaluate_claim_verifier `
  --batch-size 5 `
  --timeout 180 `
  --output evaluation/results/batch10/verifier-evaluation.json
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
python -m evaluation.run_evaluation `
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

The complete 24-example evaluation and the end-to-end Batch 9 question probe
were not run. The smoke latency is close to the timeout, and the answer/RAGAS
runner cannot start in the available Python environment because
`langchain_ollama` and `ragas` are not installed. No answer-generation latency
or Batch 10 RAGAS metric was measured. Consequently, no Batch 8-versus-Batch 10
RAGAS comparison is available and the seven-question pilot gate was not met.
Production chat remains unchanged.

Batch 10 validation in the available environment:

- `python -m unittest test_claim_verification`: **12 passed**. The timeout
  trace printed during this run is the expected simulated timeout test.
- `python -m compileall -q app evaluation`: **passed**.
- `python -m pip check`: **passed** (no broken installed requirements; this
  does not imply the backend dependencies are installed).
- `git diff --check`: **passed**.
- `python -m unittest test_context_selection test_evaluation_dataset`: 25
  tests ran; **22 passed, 3 errored** because `rank_bm25` is missing for two
  chat-route tests and `langchain_ollama` is missing when importing the
  evaluation-dataset tests.
- `pytest test_claim_verification.py test_ragas_evaluation.py`: **not run**;
  pytest is not installed. The RAGAS tests and runner also cannot import
  because `ragas` and `langchain_ollama` are missing. Thus the full backend
  regression suite and the new runner integration tests remain unverified.
