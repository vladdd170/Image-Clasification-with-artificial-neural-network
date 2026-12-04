# Image Classification with Neural Networks (MLP · CNN · Transfer Learning)

End-to-end PyTorch pipelines for two hard, imbalanced image-classification problems,
comparing a from-scratch MLP, a custom CNN, and fine-tuned ImageNet backbones across
a full suite of ablation studies.

## Problems

| Dataset | Task | Classes | Size |
|---------|------|---------|------|
| Skin lesions ("Vai de pielea mea") | Dermoscopic lesion classification | 7 (akiec, bcc, bkl, df, mel, nv, vasc) | ~10k |
| Facial emotions ("You're on candid camera") | Emotion recognition | 7 (surprise, fear, disgust, happiness, sadness, anger, neutral) | ~15k |

Both datasets are strongly imbalanced, so the primary metric is **macro-F1**, not accuracy.

## Approach

**Data pipeline** — custom `Dataset` classes per problem, Albumentations augmentations
(dataset-specific: vertical flips + 180° rotations for orientation-free lesions; horizontal
flip + mild rotation/jitter for faces), per-channel normalization, `WeightedRandomSampler`.

**Architectures**
- **MLP** — 3072→1024→256→7, BatchNorm + ReLU + dropout.
- **CNN** — 4 conv layers (32/32/64/128) + 2 FC, double 3×3 first block, global average
  pooling, BatchNorm, dropout.
- **Transfer learning** — ResNet-18 & MobileNet-v2 (ImageNet), new 7-class head, 224×224,
  full fine-tuning with **differential LR** (backbone 1e-4 / head 1e-3) and warmup + cosine.

**Ablation studies** — MLP dropout on/off · CNN BatchNorm on/off · augmentation configs
(none/geometric/color/all) · imbalance handling (baseline / weighted CE / sampler) · LR
warmup on/off. **Bonus:** self-paced curriculum learning. Model selection on macro-F1;
train/val loss, accuracy and F1 curves + confusion matrices for every run.

## Results (best models, local test)

| Dataset | Model | Macro-F1 | Accuracy |
|---------|-------|----------|----------|
| Facial emotions | **ResNet-18 (fine-tuned)** | **0.725** | 0.795 |
| Facial emotions | MobileNet-v2 | 0.682 | 0.759 |
| Skin lesions | **ResNet-18 (fine-tuned)** | **0.651** | 0.637 |
| Skin lesions | MobileNet-v2 | 0.646 | 0.621 |
| (from scratch) | CNN / MLP | 0.40–0.53 | — |

**Key findings:** fine-tuning beat from-scratch models by a wide margin (+0.20–0.28 macro-F1);
BatchNorm was the single most impactful choice for the CNN (faces: 0.31 → 0.43 macro-F1);
balancing (sampler) traded global accuracy for better minority-class recall.

## Tech stack
Python · PyTorch · torchvision · Albumentations · scikit-learn · NumPy · pandas · Matplotlib

## Project structure

Tema2-IA-Moise-Vlad-cod.ipynb # full pipeline: datasets, MLP, CNN, transfer learning, ablations, curriculum
Tema2-IA-Moise-Vlad-raport.pdf # report: architectures, ablation tables, curves, confusion matrices


## Run
Designed for Kaggle Notebooks (T4 GPU), with a Colab fallback. Add the two competition
datasets as inputs, then run top to bottom.
```bash
pip install torch torchvision albumentations scikit-learn matplotlib pandas numpy
jupyter notebook Tema2-IA-Moise-Vlad-cod.ipynb
```
