# ConWise-FT: a simple, strong baseline for few-shot adaptation of biomedical vision-language models

Code for the MIDL 2027 submission. It reproduces every experiment in the paper
and ships the aggregated per-run results, so the tables can be regenerated
without retraining.

## Method

ConWise-FT keeps BiomedCLIP (ViT-B/16) frozen, including its zero-shot
classifier: the text prototype of each class is the mean of BiomedCoOp's
per-class LLM prompts, encoded by the frozen text encoder. Only one existing
weight matrix is retrained, the 768x512 image projection `W`, starting from its
pre-trained value `W_init`.

* Image features before the projection are cached once: 100 augmented views
  (random resized crop, horizontal flip) of every training image, one view of
  every validation and test image.
* Loss: cross-entropy on the cosine logits against the frozen text prototypes
  (logit scale 100) plus `lambda * SupCon(tau)` on the normalised projected
  features. Adam, batch 64, 50 epochs, no early stopping, no tail-SWA.
* Blend: after training, `W_alpha = (1 - alpha) W_init + alpha W` with
  `alpha in {0, 0.1, ..., 1}`; the alpha with the highest validation accuracy
  (ties: lower validation loss) is kept, per configuration.
* Grid average: this is done for each of the 432 configurations of
  `lr {5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2} x lambda {0, .05, .1, .25, .5, 1, 2, 5, 10} x tau {.01, .02, .05, .1, .2, .5}`,
  and the deployed projection is the uniform average of the 432 blended
  projections. No configuration is selected.

All 432 configurations are trained together in one batched run: the
projections are stacked into one `(432, 768, 512)` tensor, the per-configuration
losses are summed, and a hand-written Adam applies a per-configuration learning
rate (`medical/trainers/ContrastivePlus/base_1.py`, `train_with_combo_grid` /
`_train_grid`). Every configuration gets the same update it would get alone.

## Repository layout

```
medical/                  ConWise-FT on the BiomedCoOp benchmark (run scripts from here)
  extract_features.py     cache BiomedCLIP features (train views, val, test, text prototypes, W_init)
  feature_store.py        on-disk feature layout and loader
  run_soup.py             few-shot: 432-grid blend-and-average, and its ablations
  run_b2n.py              base-to-novel generalization
  run_dg.py               domain generalization
  main.py                 per-configuration grid sweep (per-cell selection, default config, regret)
  analyze_soup.py         diagnostics of the grid average (appendix)
  trainers/               the trainer (base_1.py), SupCon loss, BiomedCoOp prompt ensembles
  datasets/, configs/     BiomedCoOp dataset loaders and per-dataset configs
  open_clip/              open_clip copy used to load BiomedCLIP
  scripts/gen_biomedcoop_fewshot.py   few-shot draws with BiomedCoOp's own code
probes/                   references and variants of Table 1: text_probe2.py (linear probe),
                          text_probe3.py (text-free), text_probe.py (frozen projection)
analysis/                 make_tables.py (every results table), significance.py (paired tests)
scripts/                  shell entry points for each step below
results/                  aggregated per-run outputs behind the paper's tables (13 MB)
third_party/Dassl.pytorch the Dassl package the dataset loaders import
```

## Environment

One CUDA GPU. We used Python 3.12 and the versions in `requirements.txt`
(training ran with torch 2.8.0 and transformers 4.56.1).

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/third_party/Dassl.pytorch    # the scripts in scripts/ set this themselves
```

BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) is
downloaded from the Hugging Face Hub on first use. Its 768x512 image projection
is exported once to `medical/checkpoints/biomedclip_visual_head_proj.pt`.

## Data

We use the BiomedCoOp benchmark [1] with its released splits: BTMRI, BUSI,
CHMNIST, COVID-QU-Ex (`COVID_19`), CTKidney, DermaMNIST, KneeXray, Kvasir,
LC25000 (`LungColon`), OCTMNIST and RETINA, and for domain generalization the
target sets BUID, BUSBRA, UDIAT, BTMRI-P, BTMRI-S and BRISC. Download them as
described in BiomedCoOp's `assets/DATASETS.md`
(https://github.com/HealthX-Lab/BiomedCoOp) and unpack them under one data
root, one directory per dataset with its `split_<NAME>.json`:

```
DATA_ROOT/BTMRI/{BTMRI/, split_BTMRI.json}
DATA_ROOT/BUSI/...
...
```

### Few-shot draws

The K-shot training and min(K, 4)-shot validation images for seeds 1-3 are
generated with BiomedCoOp's own code, so every method sees the same images as
the published baselines. With a checkout of BiomedCoOp (we used commit
`23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d`) and its dependencies installed:

```bash
DATA_ROOT=/path/to/data BIOMEDCOOP=/path/to/BiomedCoOp bash scripts/gen_fewshot_splits.sh
```

This writes `DATA_ROOT/<DATASET>/split_fewshot/shot_K-seed_S.json`, which
everything below reads.

## Running the experiments

Every script takes `DATA_ROOT`, `FEATURES` (feature cache, about 1.7 GB) and
`OUT` (results, default `outputs/`) from the environment. Outputs are written
in the layout of `results/`.

```bash
export DATA_ROOT=/path/to/data FEATURES=/path/to/features OUT=$PWD/outputs

bash scripts/extract_features.sh     # 1. cache features (11 datasets x 5 K x 3 seeds, + DG targets)
bash scripts/run_fewshot.sh          # 2. ConWise-FT few-shot + ablations   -> OUT/fewshot_soup
bash scripts/run_probes.sh           # 3. linear probe, text-free and frozen-projection variants
bash scripts/run_sweeps.sh           # 4. per-configuration sweeps (per-cell selection, default, regret)
bash scripts/run_b2n_dg.sh           # 5. base-to-novel and domain generalization
bash scripts/run_soup_analysis.sh    # 6. appendix: why the grid average works
```

| Paper | Script | Output read by `make_tables.py` |
|---|---|---|
| Table 1, ConWise-FT row; Table 2; Acc columns of Table 3; per-dataset and Evi-Steer appendices | `run_fewshot.sh` (`run_soup.py`, key `g432/soup_blended`) | `fewshot_soup/` |
| Table 4: without SupCon / without blend / one blend after averaging | `run_fewshot.sh` (keys `g432_nosupcon/soup_blended`, `g432/soup_noblend`, `g432/soup_raw`) | `fewshot_soup_ablation/` |
| Table 4: per-cell selection; selection-regret appendix | `run_sweeps.sh` (432 grid) | `sweep_grid432/` |
| Table 4: one default configuration (lr 1e-3, lambda 1, tau 0.05) | `run_sweeps.sh` (18-configuration grid of the yaml) | `sweep_grid18/` |
| Table 1: linear probe | `run_probes.sh` (`probes/text_probe2.py`, variant `lp768w`) | `probe_linear/` |
| Table 1: learned class vectors, no text (432 grid, blend and average) | `run_probes.sh` (`probes/text_probe3.py`) | `probe_notext_soup/` |
| Table 1: frozen `W_init` rows | `run_probes.sh` (`probes/text_probe.py`) | `probe_frozen_projection/` |
| Base-to-novel (text and appendix tables) | `run_b2n_dg.sh` (`run_b2n.py --wide_soup`) | `b2n/` |
| Domain generalization table | `run_b2n_dg.sh` (`run_dg.py --wide_soup`) | `dg/` |
| Appendix "Why the grid average works" | `run_soup_analysis.sh` (`analyze_soup.py`) | `soup_analysis/` |

Single runs, e.g. one dataset and shot count (from `medical/`):

```bash
python run_soup.py --feature_dir $FEATURES --out $OUT/fewshot_soup --datasets btmri --shots 4 --grids g432
```

## Regenerating the tables

```bash
python analysis/make_tables.py                     # from the shipped results/
python analysis/make_tables.py --results outputs   # from your own runs
python analysis/significance.py                    # bootstrap / Wilcoxon / Holm tests (shipped results)
```

`make_tables.py` prints every number of Tables 1-4, the per-dataset,
Evi-Steer, selection-regret, base-to-novel and grid-average appendices and the
domain-generalization table. Numbers of published methods are copied from their
papers and are not recomputed here; the per-dataset BiomedCoOp (its Table S8)
and Evi-Steer (its Table 1) values used by the tests are in `significance.py`.

Notes on `results/`:

* `fewshot_soup/` comes from a run that trained the union of three grids
  (`run_soup.py` default `--grids g18 g432 shell`) and reads off the 432-grid
  subset; `fewshot_soup_ablation/` comes from a separate `--grids g432` run.
  Configurations are trained independently, so both give the same `g432`
  numbers up to GPU non-determinism (at most 0.1 points on the dataset
  average; `make_tables.py` prints both). `run_fewshot.sh` runs `--grids g432`
  once and uses it for both.
* `b2n/` holds one summary per dataset (one run each); `run_b2n_dg.sh` writes a
  single `b2n_summary.csv`, which `make_tables.py` also reads.
* `sweep_grid18/` was trained with checkpoints at epochs 20-50; only epoch 50
  is used and training to epoch 50 does not depend on the earlier checkpoints.

## Runtime

On one A100 or RTX PRO 6000 GPU, training all 432 configurations on cached
features took a median of 17 s per (dataset, seed) at one shot and 97 s at
sixteen shots, including the blend scan and averaging; a full few-shot run
(11 datasets x 5 K x 3 seeds) is a few hours. The sweeps, base-to-novel and
domain-generalization runs train the same grid and cost about the same per
(dataset, K, seed); text_probe.py and text_probe2.py take 1-3 minutes per dataset and
text_probe3.py (432 configurations) about 7-8 minutes. Feature
extraction (100 BiomedCLIP passes over each K-shot set, one over each test set)
is the slowest step; we did not time it separately. We did not measure the
minimum GPU memory needed for the 432-configuration batch.

## References

[1] T. Koleilat, H. Asgariandehkordi, H. Rivaz, Y. Xiao. BiomedCoOp: Learning to Prompt for Biomedical
Vision-Language Models. CVPR 2025. Datasets, splits, few-shot sampling code and
prompt ensembles used here come from https://github.com/HealthX-Lab/BiomedCoOp
(MIT license, `medical/LICENSE_BiomedCoOp`).

## License

MIT for the code in this repository (`LICENSE`); third-party code keeps its own
license (open_clip, Dassl.pytorch, BiomedCoOp), see `LICENSE`.
