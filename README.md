# RECIPE

**RECIPE: Learning to Rank Complete Precursor Sets for Inorganic Retrosynthesis**

Jing Gao, Kaipeng Zeng, Fuyuan Xia, Jian Ma, Yufeng Li, Qifeng Li, Lin Yao, Junchi Yan

NeurIPS 2026 · Poster · [Paper](https://openreview.net/forum?id=tNsRvxgwYk)

If you find RECIPE useful, please consider giving this repository a ⭐ and citing our paper.

RECIPE first retrieves promising precursors, then ranks complete, variable-size precursor sets. The two stages are trained separately. The reranker does not receive the true number of precursors at inference.

This repository contains the final Retro and Ceder models, training and evaluation commands, single-target prediction, and checkpoint conversion. Historical architecture searches, cluster launchers, inactive charge and slot-cross-attention branches, and count-loss experiments are excluded.

## Installation

Python 3.10+ and PyTorch 2.7+ are required. Create a [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) environment:

```bash
git lfs install
git clone https://github.com/Xuwznln/RECIPE.git
cd RECIPE
conda create -n recipe python=3.11 pip -y
conda activate recipe
# Install a CUDA-compatible PyTorch build for your machine first.
python -m pip install -e .
recipe --help
```

CPU inference is supported with `--device cpu`. Full benchmark evaluation is substantially faster on a GPU. Candidate construction uses CPU workers and can require tens of GB of host memory. Reduce `--workers` for smaller machines.

## Data and checkpoints

The repository includes the benchmark splits, vocabularies, and 12 checkpoints for the main Retro and Ceder results. Install Git LFS before cloning, or run `git lfs pull` in an existing checkout to fetch the two frozen Stage-1 probability files. Single-target prediction needs only the data and checkpoints; benchmark evaluation also uses the probabilities.

```text
data/
  retro_split.csv             ceder_split.csv
  retro_precursor_id.json      ceder_precursor_id.json
probabilities/
  retro_seed20260504.npz        ceder_seed20260504.npz
checkpoints/
  retro/{generator,reranker}_{20260503,20260504,20260505}.pt
  ceder/{generator,reranker}_{20260503,20260504,20260505}.pt
```

Verify all 18 files with `python scripts/verify_assets.py`.
The data loader needs only the split CSV and precursor vocabulary; charge annotations are not required. If using your own copy of the prepared paper data, validate it with:

```bash
python scripts/prepare_data.py --dataset retro --source-dir /path/to/prepared-data --output-dir data
python scripts/prepare_data.py --dataset ceder --source-dir /path/to/prepared-data --output-dir data
```

Preserve row order and precursor IDs when using supplied probabilities. See [data format and provenance](docs/data.md).

**Note on Retro formulas:** We used pymatgen to reconstruct formulas from the elemental ratios stored in the original Retrieval-Retro checkpoint, so some formulas differ from conventional chemical notation.

## Reproduce the main results

```bash
recipe evaluate --config configs/retro.json --data-dir data \
  --probabilities probabilities/retro_seed20260504.npz \
  --checkpoint checkpoints/retro/reranker_20260503.pt checkpoints/retro/reranker_20260504.pt checkpoints/retro/reranker_20260505.pt \
  --output outputs/retro.json --device cuda:0 --workers 8

recipe evaluate --config configs/ceder.json --data-dir data \
  --probabilities probabilities/ceder_seed20260504.npz \
  --checkpoint checkpoints/ceder/reranker_20260503.pt checkpoints/ceder/reranker_20260504.pt checkpoints/ceder/reranker_20260505.pt \
  --output outputs/ceder.json --device cuda:0 --workers 8
```

Full-list inference is the default (`--chunk-size 8192`, larger than the maximum 4,928 candidates in the default protocol). Set `--chunk-size 512` to reproduce the earlier inference context without retraining.

| Dataset | Combo@1 | Combo@3 | Combo@5 | Combo@10 | Combo@20 | Combo MRR |
|---|---:|---:|---:|---:|---:|---:|
| Retro | 71.93 | 84.25 | 87.91 | 91.23 | 93.50 | 78.77 |
| Ceder | 64.21 | 76.07 | 80.90 | 86.15 | 89.60 | 71.63 |

Values are the release validation’s three-seed means in percent. See the full-precision reports in `results/`. Evaluation JSON stores Combo accuracy in percent and MRR as a fraction, and reports sample standard deviations. All test targets remain in the denominator, including candidate misses. [Reproduction details](docs/reproduction.md) explain seed usage, selection, and the distinction between conditional and full-denominator metrics.

## Predict a precursor set

```bash
recipe predict --config configs/retro.json --data-dir data \
  --generator checkpoints/retro/generator_20260504.pt \
  --reranker checkpoints/retro/reranker_20260504.pt \
  --target LiFePO4 --top-k 20 --output outputs/LiFePO4.json
```

The output contains ranked precursor formulas and raw ranking scores. Scores are not probabilities. Predictions use the dataset's fixed precursor vocabulary; they do not specify temperature, atmosphere, or other synthesis conditions.

## Train from scratch

```bash
recipe train-generator --config configs/retro.json --data-dir data \
  --seed 20260504 --output outputs/retro-generator

recipe train-reranker --config configs/retro.json --data-dir data \
  --probabilities outputs/retro-generator/probabilities.npz \
  --seed 20260503 --output outputs/retro-reranker-20260503 --workers 8
```

Repeat Stage 2 with seeds 20260504 and 20260505 while keeping the same Stage-1 probability file. Change the config to `configs/ceder.json` for Ceder. Add `--smoke` for a small end-to-end training check; its checkpoints are marked as smoke outputs and are not benchmark results.

The configs retain the paper's learning objectives, sampling, optimization, and checkpoint-selection protocol. Removing inactive parameters changes seeded initialization order, so fresh training is not a bitwise replay of the historical implementation. Use the supplied converted checkpoints to reproduce the main results.

To evaluate exported generator probabilities (including Prec. MRR):

```bash
recipe evaluate-generator --config configs/retro.json --data-dir data \
  --probabilities probabilities/retro_seed20260504.npz --output outputs/generator-metrics.json
# For Generator + metal filter, use configs/ablations/generator_metal_filter.json instead.
```


## Repository layout

```text
src/recipe/
  models.py          Formula encoders, generator, and complete-set reranker
  candidates.py      Training lists and exhaustive evaluation candidates
  chemistry.py       Set descriptors and training-corpus statistics
  descriptors.py     Train-derived prior and final dataset descriptor masks
  data.py            Fixed-split loading and formula features
  training.py        Generator and reranker optimization
  evaluation.py      Exact-set ranks, Combo accuracy, and MRR
  checkpoints.py     Portable checkpoints and research-checkpoint conversion
  cli.py             Public commands
configs/             Final dataset settings and component controls
scripts/             Asset validation, data preparation, and conversion
results/             Verified release evaluation reports
```

## Citation

```bibtex
@inproceedings{gao2026recipe,
  title={{RECIPE}: Learning to Rank Complete Precursor Sets for Inorganic Retrosynthesis},
  author={Gao, Jing and Zeng, Kaipeng and Xia, Fuyuan and Ma, Jian and Li, Yufeng and Li, Qifeng and Yao, Lin and Yan, Junchi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=tNsRvxgwYk}
}
```

## License

The RECIPE code is released under the [MIT License](LICENSE). Third-party datasets retain their original terms; the code license does not relicense source datasets. See [data provenance](docs/data.md).
