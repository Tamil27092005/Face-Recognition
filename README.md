# SubCenter-ArcFace + AdaFace Training Pipeline

A professional deep learning training pipeline for face recognition and identity classification using **SubCenter-ArcFace** and **AdaFace-inspired adaptive margin learning**. The project is designed to improve representation quality, stabilize optimization, and support higher classification performance through warmup scheduling, mixed precision training, gradient clipping, AdamW optimization, and cosine annealing with warm restarts.

## Overview

This project implements an enhanced training workflow for a metric-learning-based face recognition model. It combines discriminative margin-based classification with adaptive margin estimation and practical training improvements to support stable convergence and stronger generalization.

The training script is structured for experimentation and checkpoint-based iteration, making it suitable for academic work, benchmarking, and model refinement.

## Key Features

- SubCenter-ArcFace based classification head for robust class separation.
- AdaFace-style adaptive margin handling for quality-aware embedding learning.
- AdamW optimizer with selective weight decay grouping.
- Mixed precision training using automatic mixed precision (AMP).
- Gradient clipping for improved optimization stability.
- Label smoothing to reduce overconfidence and improve generalization.
- Linear learning-rate warmup for stable early training.
- Cosine annealing with warm restarts for smoother convergence.
- Automatic best-model and periodic checkpoint saving.
- Training history tracking for loss, accuracy, margin, and learning rate.
- Optional training curve visualization.

## Project Structure

```text
project/
├── train.py
├── model/
│   ├── backbone.py
│   ├── adaface_head.py
│   └── subcenter_arcface.py
├── data/
│   ├── train/
│   └── val/
├── checkpoints/
├── outputs/
└── README.md
```

> The exact structure can be adapted based on the current notebook or script organization.

## Training Configuration

The current configuration in the script includes:

| Parameter | Value |
|---|---:|
| Epochs | 20 |
| Initial Learning Rate | 1e-3 |
| Minimum Learning Rate | 1e-6 |
| Weight Decay | 5e-4 |
| Warmup Epochs | 2 |
| Gradient Clip | 1.0 |
| Label Smoothing | 0.1 |
| Scheduler | CosineAnnealingWarmRestarts |
| Optimizer | AdamW |
| Mixed Precision | Enabled |

## Requirements

Typical dependencies for this project are listed below:

```bash
pip install torch torchvision torchaudio tqdm numpy matplotlib
```

If the project is executed in Kaggle, most core deep learning packages may already be available in the environment.

## Expected Inputs

Before running training, ensure that the following components are defined and initialized:

- `model_adaface`: the main model instance.
- `train_loader`: PyTorch DataLoader for the training set.
- `device`: training device, usually CUDA.
- `num_classes`: total number of identity classes.
- `BATCH_SIZE`: batch size used for the DataLoader.

## Important Fix

The provided script raises the following error:

```python
NameError: name 'BATCH_SIZE' is not defined
```

This happens because `BATCH_SIZE` is printed before it is declared. Define it before the configuration print block, for example:

```python
BATCH_SIZE = 32
```

A corrected configuration block would look like this:

```python
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 2
MIN_LR = 1e-6
GRADIENT_CLIP = 1.0
LABEL_SMOOTHING = 0.1
```

## How to Run

1. Prepare the dataset and DataLoader.
2. Initialize the model, optimizer, scheduler, and loss function.
3. Set the required variables such as `BATCH_SIZE`, `device`, and `num_classes`.
4. Run the training script.
5. Monitor saved checkpoints and training curves.

Example:

```bash
python train.py
```

## Outputs

During training, the pipeline produces:

- Best model checkpoint.
- Periodic epoch checkpoints.
- Final trained model.
- Training history dictionary.
- Optional training curve image.

Example saved artifacts:

```text
subcenter_adaface_best.pth
subcenter_adaface_epoch3.pth
subcenter_adaface_epoch6.pth
subcenter_adaface_final.pth
training_curves.png
```

## Training Strategy

The training strategy is designed to balance convergence speed and stability:

- A relatively higher initial learning rate supports faster early optimization.
- Warmup reduces instability during the first few epochs.
- AdamW improves parameter updates while controlling regularization.
- Gradient clipping prevents exploding gradients.
- Label smoothing improves calibration and reduces excessive confidence.
- Cosine restarts help the model continue exploring strong local minima over time.

## Recommended Improvements

Depending on the project stage, the following additions may further strengthen the pipeline:

- Add a validation loop and validation accuracy logging.
- Track verification metrics such as TPR, FPR, ROC-AUC, and TNR.
- Save configuration files in YAML or JSON format for reproducibility.
- Add early stopping based on validation performance.
- Integrate TensorBoard or Weights & Biases for experiment tracking.
- Export inference-ready weights separately from training checkpoints.

## Use Cases

This project is suitable for:

- Face recognition research.
- Identity classification tasks.
- Metric learning experimentation.
- Academic benchmarking on recognition datasets.
- Studying adaptive margin losses in representation learning.

## Notes

- The script uses mixed precision with CUDA, so GPU execution is strongly recommended.
- File paths such as `/kaggle/working/...` should be adapted when running outside Kaggle.
- The displayed training-time summary in the script should be revised, because the current expression does not compute total training time correctly.

## License

Add the appropriate license for the project, such as MIT, Apache-2.0, or a research-only license depending on intended usage.

## Acknowledgment

This implementation is inspired by modern margin-based face recognition methods and practical deep learning optimization strategies commonly used in representation learning and biometric recognition research.
