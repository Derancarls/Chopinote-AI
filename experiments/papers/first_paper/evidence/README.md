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

## Validator

Run the validator from the repository root:

```bash
python experiments/tools/evidence.py validate
```

The validator checks the registry for schema errors and for claims that are not
backed by their referenced experiments and artifacts. Run it before any result
is written into the paper.

## Current status

No claims with a support status other than `not_tested` have been recorded yet.
The paper therefore reports no results.
