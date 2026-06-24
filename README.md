# flow-ids

A neural network that classifies network traffic flows as **benign** or **malicious**, trained on the UNSW-NB15 intrusion-detection dataset. Built from scratch in PyTorch as a hands-on way to learn classification on real, messy, imbalanced data.

The emphasis here is less on raw accuracy (network-flow data is fairly separable) and more on doing the *honest* parts right: handling class imbalance, evaluating with the correct metrics, respecting a real train/test distribution shift, and deliberately choosing an operating point on the precision/recall tradeoff rather than accepting whatever the default gives.

## What it does

Given a network flow described by its features (duration, byte counts, protocol, connection state, packet timing, and various traffic-statistic counters), the model predicts whether the flow is part of an attack.

It's a multilayer perceptron (MLP) over per-flow tabular features. An earlier plan to use a 1D convolution over windows of consecutive flows was dropped: UNSW-NB15 rows are flow records clustered by attack rather than a true time-ordered packet stream, so the temporal locality a convolution relies on is weak. Per-flow classification with an MLP is the honest fit for this data.

## Data

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) — the raw four-file distribution (~2.5M flow records, 49 columns, no headers).

- Files 1–3 are used for training and validation; file 4 is held out as the test set.
- This is a genuine **distribution shift**: the training files are ~11% attacks, the test file ~20%. The four captures span different time periods with different attack mixes. Testing across this shift is a more honest measure of generalization than a random split would be.

## Preprocessing

- Column names attached manually (the raw files ship without headers).
- Identity columns (`srcip`, `dstip`, `sport`, `dsport`) dropped — keeping them invites the model to memorize specific addresses instead of learning traffic behavior.
- Categorical text columns (`proto`, `state`, `service`) one-hot encoded — encoded once on the combined data so train and test share the same columns, with the test set re-indexed to the training column layout.
- Dirty numeric columns (stray non-numeric values) coerced and filled.
- Per-feature standardization using **training statistics only**, with a zero-variance guard so constant one-hot columns don't divide by zero.
- Validation set carved as a contiguous time-region tail of the training data (not a shuffle), so the split stays honest.

This expands to **204 input features** after one-hot encoding.

## Model

A small MLP: `204 → 256 → 512 → 512 → 256 → 2`, ReLU activations, dropout (0.3) between layers, raw logits out (softmax lives in the loss, not the model).

Trained with `CrossEntropyLoss`, Adam, and a step learning-rate scheduler. The full dataset is held resident on the GPU and batches are sliced from it directly, avoiding per-batch host-to-device copies.

## Evaluation

Because attacks are the minority class, **accuracy is misleading** (a model that predicts "benign" for everything scores ~80–90%). The project reports per-class precision, recall, and F1, plus a confusion matrix and the two numbers that matter operationally: missed attacks (false negatives) and false alarms (false positives).

### Results (test set, file 4)

At the default 0.5 decision threshold the model reaches a balanced **attack-class F1 of ~0.97**, with precision and recall both around 0.97. Test F1 came out slightly *higher* than validation F1 — the held-out time region turned out to be more separable than the validation tail, so the distribution shift was benign and the model generalizes across capture periods.

### Choosing an operating point

For a real-time intrusion detector at scale, attacks are rare and the absolute volume of false positives dominates, so **keeping the false-positive rate low** is the binding constraint. The decision threshold is tuned on the **validation set** (not test, to avoid leakage) and then applied once to test.

Raising the threshold to **0.73** holds false positives at the 0.1% target:

| metric | value |
|---|---|
| precision | 0.994 |
| recall | 0.937 |
| F1 | 0.965 |
| false alarms | 505 (0.14% of benign) |
| missed attacks | 5,587 (6.3% of attacks) |

This cuts false alarms ~5× versus the balanced operating point, at the cost of a few points of recall — a deliberate trade favoring precision, appropriate when false-positive volume is the operational pain point.

A diagnostic for the maximum recall achievable at a fixed 0.1% false-positive rate confirmed the model is near the frontier of what these features can separate at that operating point — further gains would require better features or a curve-lifting technique (ensembling, focal loss), not more threshold tuning.

## Project structure

```
.
├── data/                 # UNSW_NB15_1..4.csv
├── checkpoints/          # saved weights
└── src/
    ├── config.py
    ├── data.py           # load, clean, encode, normalize, split
    ├── model.py          # the MLP
    ├── train.py          # training loop with best-F1 checkpointing
    └── evaluate.py       # confusion matrix, per-class metrics
```

## Usage

Run from inside `src/`:

```bash
cd src
python train.py       # trains, saves best checkpoint to ../checkpoints/
python evaluate.py    # test-set metrics, confusion matrix, threshold sweep
```

Requires `torch` and `pandas`. A CUDA GPU is used automatically if available.

## What this project was for

A learning exercise in the parts of applied ML that aren't the model: cleaning real messy data, handling class imbalance, choosing honest evaluation metrics, respecting distribution shift, and treating the precision/recall threshold as a deliberate engineering decision tied to the relative cost of misses versus false alarms. For production intrusion detection, use purpose-built tooling — the value here was building it end to end and understanding every piece.

## License

MIT