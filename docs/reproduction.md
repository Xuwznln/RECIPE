# Reproduction protocol

## Final settings

| Setting | Retro | Ceder |
|---|---|---|
| Stage-1 encoder | Separate target/precursor formula Transformers | Same |
| Stage-1 formula inputs | Element identity and fraction | Same |
| Frozen Stage-1 outputs for reranker runs | seed 20260504 | seed 20260504 |
| Reranker seeds | 20260503, 20260504, 20260505 | Same |
| Candidate shortlist / retained cap | 30 / 15 | 30 / 15 |
| Allowed precursor-set sizes | 2–5 | 2–5 |
| Compatibility screen | Enabled | Enabled |
| Descriptor schema | 374 active dimensions | 367 active dimensions in the same 374-dimensional schema |
| Mixture pooling | Off | On |
| Probability residual | On | On |
| Coverage auxiliary weight | 0.03 | 0.03 |
| Validation context | chunk-512 | chunk-512 |
| Final test context | full-list | full-list |

The Ceder mask retains indices 0–361, 364, 365, 366, 367, and 370 (zero-based). The source code contains the exact formula-based descriptor calculation and train-only corpus priors. No statistics are estimated from test labels.

Training samples two 96-set lists per target, each with an exact positive and sampled negatives. Inference enumerates candidates without adding the labeled set or using its size. The fallback pool rules are preserved from the evaluated implementation. The compatibility screen ignores H, C, N, O, F, Cl, S, Br, and I when comparing target/precursor nonvolatile elements; this is a coarse heuristic, not a synthesis-feasibility oracle.

## Metrics

An exact-set match compares unordered precursor-ID sets. The one-based competition rank is one plus the number of candidates with strictly larger raw scores. Missing truths contribute zero to Combo@k and Combo MRR. JSON keys ending in `_full` use all test targets; `_valid` means conditional on exact-set availability and must not be quoted as full-denominator accuracy. MRR is stored on a 0–1 scale.

Stage-1 precursor coverage follows the benchmark's `max(k, truth_set_size)` inspection prefix, used only for evaluation. It is not the same as exact-set Combo@k.

## Selection and random seeds

Stage 1 selects a checkpoint by validation precursor Top-20. Stage 2 selects by validation conditional Combo@1 with chunk-512 inference. Availability is constant across epochs for a fixed generator, so this induces the same ordering as full-denominator validation Combo@1. Final full-list evaluation reuses the selected checkpoints.

Stage-1 table rows vary generator seeds. Stage-2 table rows hold generator seed 20260504 fixed and vary reranker seeds. Do not average seed-paired pipelines and label that as the reported three-seed experiment.

The release removes inactive parameterized modules. Checkpoint conversion drops their weights and removes the 32 identically zero charge channels from the reranker's first projection. Supplied checkpoint evaluation is checked against the original implementation. Fresh training follows the same optimization recipe but has a different initialization RNG trajectory after this cleanup; it is not claimed to reproduce historical checkpoints bit for bit.

## Component controls

The release includes configurations for these Retro experiments from Table 4.

| Paper row | Config |
|---|---|
| RECIPE | `configs/retro.json` |
| w/o prob. res. | `configs/ablations/without_probability_residual.json` |
| cov. loss off | `configs/ablations/without_coverage_loss.json` |
| Generator + metal filter | `configs/ablations/generator_metal_filter.json` |

Use the Retro benchmark command in the README for the full model. For each reranker ablation, train Stage 2 with the supplied config and evaluate the resulting checkpoints using full-list inference. Both ablations keep mixture pooling off and reuse the frozen Stage-1 probabilities from seed 20260504.

```bash
for variant in without_probability_residual without_coverage_loss; do
  config="configs/ablations/$variant.json"
  out="outputs/table4/$variant"
  probs=probabilities/retro_seed20260504.npz
  for seed in 20260503 20260504 20260505; do
    recipe train-reranker --config "$config" --probabilities "$probs" --seed "$seed" --output "$out/$seed"
  done
  recipe evaluate --config "$config" --probabilities "$probs" --chunk-size 8192 \
    --checkpoint "$out/20260503/reranker.pt" "$out/20260504/reranker.pt" "$out/20260505/reranker.pt" \
    --output "$out/metrics.json"
done
```

`Generator + metal filter` evaluates the three supplied generator checkpoints directly. Its config sets `filter_probabilities: true` to filter probabilities before threshold decoding. The reranker's `compatibility_filter` prunes its candidate pool. Run these commands from the repository root.

```bash
config=configs/ablations/generator_metal_filter.json
for seed in 20260503 20260504 20260505; do
  out="outputs/table4/generator_metal_filter/$seed"
  recipe export-probabilities --config "$config" --checkpoint "checkpoints/retro/generator_$seed.pt" --output "$out/probabilities.npz"
  recipe evaluate-generator --config "$config" --probabilities "$out/probabilities.npz" --output "$out/metrics.json"
done
```

Report the mean and sample SD across those three files for `metrics.combo_1`, `combo_5`, `combo_20`, and `mrr` (multiply MRR by 100).

The final manuscript does not report the exploratory count-loss sweep or the descriptor-group removal table. Those experiments and launch scripts are excluded. Mixture pooling remains implemented because the final Ceder model uses it.
