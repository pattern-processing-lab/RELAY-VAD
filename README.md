# RELAY-VAD

Weakly supervised video anomaly detection on UCF-Crime and XD-Violence.

## Setup

```bash
conda env create -f environment.yml
conda activate relay-vad
```

For pip, use Python 3.13 and `pip install -r requirements.txt` (CUDA 13.0).

## Data

Place [PE](https://github.com/facebookresearch/perception_models) features in
`data/{ucf,xd}/pe/<id>.npy` and [SimCSE](https://github.com/princeton-nlp/SimCSE)
embeddings of [SwinBERT](https://github.com/microsoft/SwinBERT) captions in
`data/{ucf,xd}/simcse/<id>_emb.npy`. Video IDs are in `list/`.

We used the semantic descriptions from [PRISM](https://github.com/ytC2026/ICML2026-PRISM)
with our [category-conditioned prompts](extractors/prism_prompts.py) to
[extract features](extractors/prism.py) and [compute training scores](relay_vad/prism_cache.py).
Raw feature extraction requires the upstream environments.

## Test and train

```bash
python test.py --dataset ucf --stage student --seed 42
python test.py --dataset xd --stage teacher --seed 42
python train.py --dataset ucf --seed 42
python train.py --dataset xd --seed 42 --teacher weights/xd/teacher/seed42.pkl
```

Weights are in `weights/<dataset>/<stage>/seed<seed>.pkl` for seeds 42, 77, 123, 234 and 2026.
Training saves both stages under `outputs/<dataset>/seed<seed>/` unless a Teacher is supplied.
Use `test.py --checkpoint <path>` to evaluate a new model.
