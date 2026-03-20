# FINCH: Adaptive Evidence Weighting for Audio-Spatiotemporal Fusion

[![arXiv](https://img.shields.io/badge/arXiv-2602.03817-b31b1b.svg)](https://arxiv.org/abs/2602.03817)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Workflow](https://img.shields.io/badge/workflow-uv%20%2B%20PyTorch-4B8BBE)

Official implementation of **FINCH**, a framework for bioacoustic species identification that fuses audio evidence with spatiotemporal priors from [eBird](https://ebird.org/). The model uses a frozen NatureLM-style audio encoder and learns how much weight to give the audio stream versus the prior at each example.

```mermaid
flowchart LR
    A["Audio clip"] --> B["Audio encoder"]
    C["Location and date"] --> D["eBird prior"]
    B --> E["Adaptive fusion gate"]
    D --> E
    E --> F["Posterior species ranking"]
```

## Quickstart

You will need:

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- a CUDA-capable GPU for practical training
- BirdCLEF-style audio data
- HuggingFace access for the NatureLM dependency stack if you use the full audio encoder path

```bash
uv sync --no-install-project

cd NatureLM-audio
uv pip install -r requirements.txt
cd ..

huggingface-cli login
```

## Data Layout

Expected directory structure:

```text
Data/
  cbi/
    train.csv
    train_audio/
      abythr1/
        XC123456.mp3
      amerob/
        ...
```

`train.csv` should include at least:

- `species`
- `ebird_code`
- `filename`
- `latitude`
- `longitude`
- `date`

The precomputed prior cache at `Data/cbi/priors_cache_temp_1766584745.h5` is already included, so you do not need to download raw eBird raster tiles for the default workflow.

## Training

Training uses `Scripts/train_weighted_fusion.py` in two stages.

### Stage A

Learns a global scalar fusion weight:

```bash
cd Scripts

uv run python train_weighted_fusion.py \
  --stage A \
  --data_dir ../Data/cbi \
  --priors_cache ../Data/cbi/priors_cache_temp_1766584745.h5 \
  --save_dir ../checkpoints_fusion_stage_a \
  --epochs 30 \
  --batch_size 64 \
  --lr 0.001 \
  --weight_decay 0.01 \
  --warmup_ratio 0.1 \
  --val_split 0.1 \
  --pooling mean \
  --device cuda \
  --num_workers 4
```

### Stage B

Replaces the scalar weight with a learned gate:

```bash
uv run python train_weighted_fusion.py \
  --stage B \
  --data_dir ../Data/cbi \
  --priors_cache ../Data/cbi/priors_cache_temp_1766584745.h5 \
  --save_dir ../checkpoints_fusion \
  --epochs 30 \
  --batch_size 96 \
  --lr 0.001 \
  --weight_decay 0.01 \
  --warmup_ratio 0.1 \
  --val_split 0.1 \
  --pooling mean \
  --w_max 2.0 \
  --gate_hidden_dim 64 \
  --device cuda \
  --num_workers 4
```

To warm-start Stage B from Stage A, add:

```bash
--resume ../checkpoints_fusion_stage_a/checkpoint_epoch30.pth
```

## Evaluation

```bash
cd Scripts

uv run python evaluate_models_fast.py \
  --data_dir ../Data/cbi \
  --priors_cache ../Data/cbi/priors_cache_temp_1766584745.h5 \
  --checkpoints ../checkpoints_fusion_stage_a/best_model.pth ../checkpoints_fusion/best_model.pth \
  --batch_size 64 \
  --device cuda \
  --num_workers 4
```

Or use the wrapper script:

```bash
bash Scripts/eval_cbi.sh
```

## Repository Layout

- `Models/`: fusion models and prior-gating modules.
- `Scripts/train_weighted_fusion.py`: main training entry point.
- `Scripts/evaluate_models_fast.py`: evaluation and benchmarking.
- `Scripts/eBirdPrior.py`: eBird prior utilities.
- `pyproject.toml`: dependency management via `uv`.

## Reproducibility Notes

- Default seed is `42`.
- W&B logging is enabled by default; pass `--no_wandb` if needed.
- Evaluation uses the validation split produced by `--val_split`.
- If you hit GPU memory limits, reduce `--batch_size`.
- Use `uv sync --no-install-project` because this repository is organized as a research codebase rather than a polished Python package.

## Citation

```bibtex
@article{ovanger2026adaptive,
  title   = {Adaptive Evidence Weighting for Audio-Spatiotemporal Fusion},
  author  = {Oscar Ovanger and Levi Harris and Timothy H. Keitt},
  journal = {arXiv preprint arXiv:2602.03817},
  year    = {2026},
  url     = {https://arxiv.org/abs/2602.03817}
}
```

## License

Released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
