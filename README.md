# bcn-architecture-cnn

A four-class image classifier for Barcelona architectural styles, built end to end: image scraping, MD5 deduplication, manual curation of a 407-image dataset, ResNet-18 transfer learning with two-stage fine-tuning, evaluation on a held-out test split with confusion matrix and confidently-wrong analysis.

Submitted as my BTS-AI-01 assignment on the Masters in Big Data and AI Artificial Intelligence module. Final test accuracy 96.77%.

## Headline results

| Metric | Value |
|---|---|
| Test accuracy | **96.77%** |
| Test loss | 0.0994 |
| Validation accuracy (best) | 95.08% |
| Train accuracy (final) | 100.00% |
| Dataset | 407 labelled images, 4 classes |
| Train / val / test | 284 / 61 / 62 |
| Backbone | ResNet-18 (ImageNet pretrained) |
| Training | Stage A: head only, 5 epochs. Stage B: full unfreeze, 10 epochs. |

## The four classes

| slug | what it looks like | labelled count |
|---|---|---|
| `modernista` | Gaudi, Domenech i Montaner. Organic, colourful facades. | 129 |
| `eixample` | Chamfered corners, uniform grid blocks (Cerda plan). | 92 |
| `gothic_quarter` | Narrow stone buildings, archways, medieval layout. | 99 |
| `olympic_modern` | Glass and steel from the 90s onwards. MACBA, Diagonal Mar. | 87 |

## Figures

All five charts produced by the evaluation notebook live in [`notebooks/figures/`](notebooks/figures/) and are also embedded inline in the notebook's output cells.

- `dataset_counts.png` - class balance after curation.
- `stage_a_curves.png` - training and validation loss / accuracy curves for the head-only stage.
- `stage_b_curves.png` - training and validation curves for the full unfreeze stage.
- `confusion_matrix.png` - test-set confusion matrix.
- `confidently_wrong.png` - twelve test images where the model was most confident in the wrong answer, with predicted vs ground-truth labels.

A polished writeup of the project is in [`docs/cnn_barcelona_results.pdf`](docs/cnn_barcelona_results.pdf).

## What I built and what's the scaffold

The scaffold is the lecturer's: `scrape.py`, `label_helper.py`, the `utils/` package (`dataset.py`, `dedup.py`, `plotting.py`), the notebook structure with prompt cells, and the lecturer's 20-image-per-class starter dataset. Authored by **Ricardo Garcia Gutierrez** for the BTS Masters AI module.

My contribution:

- **Dataset growth.** Ran `scrape.py` then `label_helper.py` to take the labelled set from 20 images per class to 87-129 per class. 407 curated images total. Discarded everything that was a logo, an interior, a person blocking the building, or a class-ambiguous shot.
- **Model code.** The `RNN`-equivalent CNN cells: dataset wiring with stratified split, ResNet-18 transfer learning setup, the two-stage training loop (head-only Adam at LR 1e-3 then full-unfreeze Adam at LR 1e-4), the evaluation logic.
- **Two-stage training run.** Stage A heated the classifier head in five epochs (training accuracy 28% → 82%, val 41% → 84%). Stage B unfroze the rest of the network for ten epochs and pushed val from 89% to 95%.
- **Evaluation and analysis.** Confusion matrix, per-class accuracy, the confidently-wrong grid as a qualitative error audit, written conclusions tying back to what the misclassifications reveal about class boundaries.

## How to reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cnn-bcn --display-name "Python (cnn-bcn)"

# Open the notebook. Kernel: Python (cnn-bcn). Run top to bottom.
jupyter notebook notebooks/cnn_barcelona.ipynb
```

The repo ships with the 407 labelled images committed under `data/labeled/`, so the notebook trains from scratch without needing the scraping step. On Apple Silicon (MPS) the full two-stage run takes around 5 minutes.

To grow the dataset further before training:

```bash
python scrape.py            # downloads candidates to data/raw/<class>/
python label_helper.py      # keyboard k/d to keep/discard, deduplicates against labelled/
```

## Repo layout

```
bcn-architecture-cnn/
├── notebooks/
│   ├── cnn_barcelona.ipynb           # the deliverable, all cells executed
│   └── figures/                      # output PNGs from the notebook
├── scrape.py                         # icrawler-based image scraper
├── label_helper.py                   # CLI for keyboard curation
├── utils/
│   ├── dataset.py                    # ImageFolder + stratified split
│   ├── dedup.py                      # MD5 dedup primitives
│   └── plotting.py                   # training curves, confusion matrix
├── data/
│   ├── labeled/<class>/              # curated dataset (407 images)
│   └── raw/<class>/                  # scratch buffer, gitignored
├── docs/
│   └── cnn_barcelona_results.pdf     # polished writeup
├── requirements.txt
└── README.md
```

## What I'd extend next

- Replace the manual curation step with an active-learning loop. After Stage A, predict on `raw/`, queue the lowest-confidence predictions for human review first, retrain.
- Profile failure modes more carefully. The confidently-wrong grid hints at modernista vs eixample being the dominant confusion. A targeted scrape on that boundary would lift accuracy further.
- Try MobileNetV3 with quantisation to get a small enough model to run as a Gradio demo for an end user to upload a phone photo.
- Build a thin FastAPI inference endpoint and dockerise it. Same pattern as `flight-data-s3-ingest`, applied to this model.
