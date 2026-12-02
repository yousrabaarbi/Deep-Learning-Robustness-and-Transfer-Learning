# ResNet-18 Transfer Learning on CIFAR-10

## Project overview

This project investigates transfer learning,
fine-tuning depth, optimizer selection,
regularization and independent test performance.

The model is initialized from pretrained
ImageNet weights rather than trained from scratch.

## Experiments

- EXP06: Dataset and model preparation
- EXP07: Fine-tuning depth comparison
- EXP08: Learning rate and optimizer comparison
- EXP09: Augmentation and regularization
- EXP10: Independent test evaluation

## Dataset

CIFAR-10:
- Training: 40,000 images
- Validation: 10,000 images
- Test: 10,000 images

## Main results

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Frozen | 83.19% | 84.03% |
| Partial | 92.15% | 91.94% |
| Full | 93.56% | 93.44% |
| Optimized | 94.01% | 93.68% |
| Final | 95.01% | 94.81% |

## Final selected configuration

- Architecture: ResNet-18
- Optimizer: SGD
- Learning rate: 0.001
- Momentum: 0.9
- Weight decay: 0.001
- Label smoothing: 0.1
- Data augmentation: Enabled
- Training epochs: 10
- Selected epoch: 9
- Random seed: 42

## Main findings

- Test accuracy improvement: 10.78 percentage points
- Relative error reduction: 67.50%
- Significant final model comparisons: 4/4
- Total parameters: 11,181,642
- Model size: approximately 42.73 MiB

## Directory structure

- config.json: Experiment configuration
- data/: Dataset and split information
- checkpoints/: Pretrained and fine-tuned weights
- results/: Experiment results and figures

## Reproducibility

Run the original experiment notebooks in numerical
order from EXP06 to EXP10 using the corresponding
saved inputs and checkpoints.

The notebook source files must be exported separately
from Kaggle and added to the final repository.

## Scope

These experiments concern non-biometric CIFAR-10
image classification. They are separate from the
face recognition robustness study.

## Limitations

The training experiments used a single random seed.
The final configuration combines multiple changes,
including longer training.

Inference benchmarks exclude preprocessing and
data transfer.