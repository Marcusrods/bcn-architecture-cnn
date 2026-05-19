# bcn-architecture-cnn

A four-class image classifier for Barcelona architectural styles. Built end to end: image scraping, MD5 deduplication, manual curation, train/val/test split, ResNet-18 transfer learning, evaluation with confusion matrix and confidently-wrong analysis.

Submitted as my BTS-AI-01 assignment on the Masters in Big Data and AI Artificial Intelligence module.

## The four classes

| slug | what it looks like |
|---|---|
| `modernista` | Gaudi, Domenech i Montaner. Organic, colourful facades. |
| `eixample` | Chamfered corners, uniform grid blocks (Cerda plan). |
| `gothic_quarter` | Narrow stone buildings, archways, medieval layout. |
| `olympic_modern` | Glass and steel from the 90s onwards. MACBA, Diagonal Mar. |

## What this proves

- **End-to-end CV pipeline.** Image acquisition, dedup, labelling, training, evaluation. Not just a model on a clean dataset.
- **PyTorch fluency.** Custom `Dataset`, `DataLoader`, stratified split, `transforms.Compose` with augmentation, `nn.CrossEntropyLoss`, AdamW with weight decay.
- **Transfer learning.** Pretrained ResNet-18 from `torchvision.models`, two-phase fine-tune (head only, then unfreeze).
- **Data engineering for ML.** MD5 deduplication across crawlers and against the labelled set so train/val/test don't share images. Manual curation CLI (`label_helper.py`) with keyboard-driven keep/discard.
- **Evaluation honesty.** Confusion matrix, per-class accuracy, top "confidently wrong" predictions visualised side-by-side with the ground truth.

## Attribution

The scaffold for this assignment, including `scrape.py`, `label_helper.py`, the `utils/` package (`dataset.py`, `dedup.py`, `plotting.py`), the notebook template, and the 20-images-per-class starter labelled dataset, was authored by my lecturer **Ricardo Garcia Gutierrez** for the BTS Masters AI module.

**My contribution** is the completed notebook in `notebooks/cnn_barcelona.ipynb` - the model definition, the two-phase training loop, the evaluation logic, the analysis section. The scraping I ran to grow the labelled set from 20 to a usable size, and the training results, are also mine.

## How to run

### Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cnn-bcn --display-name "Python (cnn-bcn)"
```

### Phase 0 - check what's there

```bash
ls data/labeled/{modernista,eixample,gothic_quarter,olympic_modern} | head
```

The repo ships with the 20-or-so instructor images per class. The notebook will train on those, but four classes at ~20 images each is too small to generalise. Grow the set with Phase 1 below.

### Phase 1 - grow the dataset

```bash
python scrape.py            # downloads ~100 candidates per class to data/raw/
python label_helper.py      # keyboard k/d to keep/discard, dedup against labeled/
```

Aim for at least 80-100 images per class before training.

### Phase 2 - train and evaluate

```bash
jupyter notebook notebooks/cnn_barcelona.ipynb
```

The notebook runs top-to-bottom on a fresh kernel. On Apple Silicon (M-series), it uses the MPS backend; on Intel or CUDA hardware it picks the right device. Two-phase training: head only for 5 epochs (`[A]`), then unfreeze for 10 epochs (`[B]`).

### Phase 3 - read the evaluation

The notebook ends with a confusion matrix, per-class accuracy, and a grid of the 12 most confidently-wrong predictions. The confidently-wrong grid is usually the most useful thing in the analysis - it surfaces image quality issues, class overlap, and weakly-labelled images that should be reviewed.

## Repo layout

```
bcn-architecture-cnn/
├── notebooks/
│   └── cnn_barcelona.ipynb     # the deliverable
├── scrape.py                   # icrawler-based image scraper
├── label_helper.py             # CLI for keyboard curation
├── utils/
│   ├── dataset.py              # ImageFolder + stratified split
│   ├── dedup.py                # MD5 dedup primitives
│   └── plotting.py             # training curves, confusion matrix
├── data/
│   ├── labeled/<class>/        # curated training data (ships with starter set)
│   └── raw/<class>/            # scratch buffer for new candidates (gitignored)
├── figures/                    # outputs of the evaluation cells
├── requirements.txt
└── README.md
```

## Status

The repo is set up to run. The training results in `figures/` will be populated once I run the full pipeline on my Mac with the grown dataset. Pinned commit at that point will mark the "results landed" milestone.

## What I'd extend

- Replace the manual curation step with an active-learning loop: train, predict on `raw/`, queue the lowest-confidence predictions for human review first.
- Add a small Gradio or Streamlit front-end so a user can upload a phone photo and see the predicted class with confidence.
- Profile the model's failure modes more carefully - is olympic_modern hurt by the lower image count, or is the class itself easier to confuse with eixample blocks shot at certain angles?
- Try a smaller model (MobileNetV3) and quantise for on-device inference.
