# Evidence Registry

`evidence/registry.json` is the **evidence registry** for this paper. It is the
single source of truth for every result the paper is allowed to state. The file
itself is owned by the experiment tooling (not by the paper-writing agent); do
not hand-edit it from this directory.

## The rule

The paper-writing agent may **only** state results that appear in the registry
with a support status other than `not_tested`. If a sentence in
`sections/*.tex` would need evidence, and no registry entry supports it, that
sentence must be a clearly marked placeholder or must say "not yet tested /
evidence pending". Never type a number, p-value, confidence interval, effect
size, or human-evaluation score into the paper by hand.

- `supported` — the claim may be stated as a result.
- `partially_supported` — the claim may be stated only with the qualification
  recorded in the entry.
- `unsupported` — report as a negative result, with the same prominence as a
  positive one; do not delete the claim.
- `not_tested` — not a result; it may only appear as "pending" in the paper.

## Entry schema

Each claim in `registry.json` has the following fields:

| Field | Meaning |
|---|---|
| `claim_id` | Stable identifier for the claim (cited from the paper) |
| `claim` | The claim in one sentence, as it would be written in the paper |
| `rq` | The research question it addresses (`RQ1`–`RQ6`) |
| `experiment_ids` | The experiment/run identifiers the claim draws on |
| `metric` | The metric or metrics used |
| `analysis` | The analysis that produced the result (comparison, CI, effect size, correction) |
| `benchmark_reports` | Benchmark report artifacts backing the claim |
| `generated_works` | Archived generated samples backing the claim |
| `support` | One of `supported` / `partially_supported` / `unsupported` / `not_tested` |

## Validator (v0.4.6 — strict evidence chain)

Run the validator from the repository root:

```bash
python experiments/tools/evidence.py validate
python experiments/tools/evidence.py hash      # print SHA-256 of evidence files
```

The validator checks the chain Claim → Experiment ID → Run Manifest →
Checkpoint → Metric Source → Raw Benchmark Report → Generated MusicXML:

- run directory exists, `manifest.json` parses and has required fields,
  `manifest.experiment_id` matches the directory, status is `completed`
  (`completed_with_warnings` / `incomplete` / failed are rejected);
- the run must be `run_mode: research` with `formal_research: true`
  (development/smoke/synthetic runs cannot support paper claims);
- benchmark report, generated MusicXML and analysis must live **inside the
  listed experiment's run directory** (external paths, `..` escapes and
  symlinks pointing outside are rejected);
- benchmark report must be a valid report (meta/counts/L1_legality, matching
  benchmark_version/metrics_version/seeds_snapshot) and belong to the
  experiment (`meta.submission.model` / `meta.selection_salt` carry the
  experiment ID);
- generated works must be real MusicXML (`score-partwise` + `part` + notes),
  not empty files or arbitrary XML;
- the claimed `metric` must actually exist in the raw artifacts
  (`eval_metrics.jsonl` / `train_metrics.jsonl` / `benchmark_report.json` /
  `analysis/analysis.json`);
- `evidence_hashes` (optional per claim: path → sha256) is verified; a modified
  evidence file is reported as a hash mismatch. Use `hash` to generate the map.

Run it before any result is written into the paper.

## Current status

No claims with a support status other than `not_tested` have been recorded yet.
The paper therefore reports no results.
