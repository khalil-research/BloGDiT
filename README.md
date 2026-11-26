# Blocked Gibbs meets Diffusion Transformers: Unsupervised Learning for Constraint Optimization

**NeurIPS 2026** · [Project page](https://khalil-research.github.io/BloGDiT/) · [Paper](https://arxiv.org/abs/2605.25129)

BloGDiT is a diffusion Transformer for unsupervised constraint optimization. It resamples subsets of variables at each denoising step and shrinks those subsets over time, moving from broad exploration to targeted refinements. 

## Getting started

```bash
python -m pip install -r requirements.txt
```

Download [the data](https://drive.google.com/file/d/13jr5YspLBWODRYZAUuC5sKcvclwioFdV/view?usp=sharing) to the repository root. Extract it there to create `data/` with the benchmarks for all four tasks.

```bash
unzip BloGDiT-paper-data.zip
```

Use `--help` with any of the experiment scripts to see its options.

## Usage

Run a one-epoch example from the repository root with the benchmark datasets in `data/`.

```bash
mkdir -p results
python main.py --epochs 1 --inference-steps 1
python main_mis.py --epochs 1 --inference-steps 1
```


<details>
<summary>Paper configurations</summary>

```bash
mkdir -p results

# Sudoku
python main.py --dropout 0.2 --selection-strategy margin \
  --subset-ratio 0.9 --subset-schedule log --subset-annealed 0.5

# Graph coloring
python main_coloring.py --batch-size 128 --layer-count 4 --selection-strategy related \
  --subset-ratio 0.9 --subset-schedule log --subset-annealed 0.5

# Maximum independent set, RB-large
python main_mis.py --batch-size 128 --layer-count 4 --selection-strategy critical \
  --gumbel --tau 0.2 --init-ratio 0.1 --eval-datasets large --multistart 10 \
  --subset-ratio 0.9 --subset-schedule log --subset-annealed 0.3 --inference-steps 1000

# MaxCut
python main_cut.py --batch-size 128 --layer-count 4 --selection-strategy margin \
  --subset-ratio 0.9 --subset-schedule log --subset-annealed 0.5 --eval-datasets ood
```

The paper also reports DiT baselines and additional benchmark settings. For the MaxCut table, evaluate the same checkpoint for runs 2–20 with `--no-train` and a distinct `--runid`, then take the best 180-second cut per graph across the 20 runs. Fresh training runs and time-limited evaluations can yield different scores.

</details>

## Code structure

| File | Purpose |
| --- | --- |
| [`main.py`](main.py) | Trains and evaluates Sudoku models. |
| [`main_coloring.py`](main_coloring.py) | Trains and evaluates graph coloring models. |
| [`main_mis.py`](main_mis.py) | Trains and evaluates maximum independent set models. |
| [`main_cut.py`](main_cut.py) | Trains MaxCut models and evaluates them on Gset graphs. |
| [`blogdit/model.py`](blogdit/model.py) | Defines the Transformer, input embeddings, and learned reverse diffusion step. |
| [`blogdit/ams.py`](blogdit/ams.py) | Selects which variables to resample using the random, critical, margin, and related strategies. |
| [`blogdit/noise.py`](blogdit/noise.py) | Defines the forward Gaussian noise kernel, schedules, and noise-matching term. |
| [`blogdit/diffusion_trainer_latent.py`](blogdit/diffusion_trainer_latent.py) | Runs training, combines loss terms, and saves checkpoints. |
| [`blogdit/sampler.py`](blogdit/sampler.py) | Runs reverse diffusion and decodes latent variables into discrete assignments. |
| [`blogdit/csptask.py`](blogdit/csptask.py) | Loads task data and builds constraint graphs and masks. |
| [`blogdit/criterion.py`](blogdit/criterion.py) | Defines task losses, objectives, and constraint satisfaction metrics. |
| [`blogdit/evaluator.py`](blogdit/evaluator.py) | Measures solution quality under iteration and time budgets. |
| [`blogdit/analysis.py`](blogdit/analysis.py) | Runs benchmark evaluations and writes summary CSVs. |
| [`blogdit/utils.py`](blogdit/utils.py) | Defines command-line arguments shared by the experiment scripts. |
| [`requirements.txt`](requirements.txt) | Lists the Python dependencies. |

## Citation

```bibtex
@inproceedings{xu2026blocked,
title={Blocked Gibbs meets Diffusion Transformers: Unsupervised Learning for Constraint Optimization},
author={Yudong Xu and Wenhao Li and Xiaoyu Wang and Scott Sanner and Elias Boutros Khalil},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=z5oDNb2lwJ}
}
```
