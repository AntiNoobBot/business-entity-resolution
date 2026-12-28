# Comparing decision thresholds

Use `er-lab sweep` to compare a fixed set of candidate pairs at several
decision thresholds on labelled development data. No external models or
dependencies are needed. The same candidate universe is evaluated at every
threshold so retrieval coverage remains distinct from decision quality.

## Try the synthetic fixture

From the repository root after an editable install:

```bash
er-lab sweep --truth examples/threshold-sweep/truth.tsv --scores examples/threshold-sweep/scores.tsv --thresholds 0.5 0.7 0.9
```

| Threshold | Macro F0.5 | False positives | False negatives |
| ---: | ---: | ---: | ---: |
| 0.5 | 0.666667 | 1 | 0 |
| 0.7 | 1.000000 | 0 | 0 |
| 0.9 | 0.666667 | 0 | 1 |

These are synthetic examples, not challenge results.

## Input format

Provide UTF-8 tab-separated files. The truth file has columns
`source1_entity_id` and `matched_entity_ids`, with a row for every source
entity, including singletons. Targets are comma-separated; an empty target
field represents a singleton. See [synthetic truth](../examples/threshold-sweep/truth.tsv).

The score file has columns `source1_entity_id`, `target_entity_id`, and `score`.
Scores must be finite numbers in the inclusive range 0 to 1. Duplicate pairs
are combined by maximum score. Unknown source IDs are rejected; target IDs must
start with S2- or S3-. A source record without scored candidates still receives
an empty prediction. See [synthetic scored pairs](../examples/threshold-sweep/scores.tsv).

## Output and policy

The command returns JSON containing each unique threshold in ascending order,
its macro F0.5, counts, micro metrics, candidate recall, and oracle score.
`best_threshold` maximizes macro F0.5; exact metric ties prefer the larger
threshold. One-owner matching is enabled by default: a target is assigned to
its highest-scoring source, with tied scores resolved lexically by source ID.
Use `--allow-shared-targets` only when multiple source owners are valid for
your task.

Treat threshold selection as development, not final evaluation. Choose on
development data and report performance on a separate held-out dataset. The
tool is in-memory and reruns the selection for each threshold; it is not
intended for the archive's tens of millions of historical candidate pairs.
