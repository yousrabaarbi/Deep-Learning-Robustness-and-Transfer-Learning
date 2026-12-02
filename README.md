
# Deep Learning: Robustness and Transfer Learning

**Rayane Baghdad Jamai and Yousra Baarbi**  
Al Akhawayn University

## Project Overview

This project investigates deep learning model robustness and transfer learning through two separate studies conducted on Kaggle using GPU acceleration.

The project consists of ten experiments covering model evaluation, image degradation, statistical analysis, fine-tuning, hyperparameter optimization and computational efficiency.

## 1. Face Recognition Robustness (EXP01–EXP05)

This study evaluates the robustness of pretrained FaceNet-style and ArcFace-style models using the Labeled Faces in the Wild (LFW) dataset under different image quality conditions.

### Models and Methods

- FaceNet-style: Inception-ResNet-v1 pretrained on VGGFace2.
- ArcFace-style: ResNet-50 pretrained on WebFace600K.
- MTCNN for face detection.
- 512-dimensional facial embeddings.
- Cosine similarity for embedding comparison.

### Dataset

- 13,233 facial images.
- 6,000 verification pairs.
- 1,680 identities for closed-set identification.
- 25 image quality perturbations.

### Experiments

| Experiment | Description |
|---|---|
| EXP01 | Clean baseline evaluation |
| EXP02 | Image quality perturbations |
| EXP03 | Statistical model comparison |
| EXP04 | Detector ablation |
| EXP05 | Rotation and pose sensitivity |

### Main Results

| Condition | FaceNet-style | ArcFace-style |
|---|---:|---:|
| Clean rank-1 accuracy | 90.18% | 92.56% |
| Mean rank-1 under quality degradation | 73.73% | 89.11% |
| Severe Gaussian blur | 14.11% | 81.49% |
| Resolution reduced to 1/8 | 23.63% | 82.26% |
| 40% occlusion | 16.31% | 66.31% |
| 45-degree rotation | 70.00% | 12.26% |

ArcFace-style embeddings demonstrated greater robustness under most tested image quality degradations, while FaceNet-style embeddings performed better under severe in-plane rotation.

Both models were evaluated using frozen pretrained weights.

## 2. CIFAR-10 Transfer Learning (EXP06–EXP10)

This study investigates the impact of fine-tuning depth, optimizer selection, data augmentation and regularization on an ImageNet-pretrained ResNet-18 architecture.

### Dataset

| Split | Number of Images |
|---|---:|
| Training | 40,000 |
| Validation | 10,000 |
| Independent test | 10,000 |
| Total | 60,000 |

The dataset contains 10 balanced image classes. Images were resized to 128 × 128 pixels for model training and evaluation.

### Experiments

| Experiment | Description |
|---|---|
| EXP06 | Dataset and pretrained model preparation |
| EXP07 | Frozen, partial and full fine-tuning |
| EXP08 | Learning rate and optimizer optimization |
| EXP09 | Data augmentation and regularization |
| EXP10 | Independent test evaluation |

### Main Results

| Configuration | Validation Accuracy | Test Accuracy |
|---|---:|---:|
| Frozen backbone | 83.19% | 84.03% |
| Partial fine-tuning | 92.15% | 91.94% |
| Full fine-tuning | 93.56% | 93.44% |
| Optimized optimizer | 94.01% | 93.68% |
| Final selected model | 95.01% | 94.81% |

### Final Model Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet-18 |
| Pretrained weights | ImageNet |
| Optimizer | SGD |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Weight decay | 0.001 |
| Label smoothing | 0.1 |
| Data augmentation | Enabled |
| Training epochs | 10 |
| Selected epoch | 9 |
| Random seed | 42 |

### Statistical Analysis

- Test accuracy improvement: 10.78 percentage points.
- Relative classification error reduction: 67.50%.
- Additional correct predictions: 1,078.
- Final accuracy 95% confidence interval: [94.36%, 95.23%].
- Statistically significant pairwise comparisons: 9 out of 10.
- Significant final model comparisons: 4 out of 4.

Statistical analysis was performed using Wilson confidence intervals, paired bootstrap resampling, exact McNemar tests and Holm correction.

### Computational Efficiency

| Metric | Final Model |
|---|---:|
| Total parameters | 11,181,642 |
| Checkpoint size | 42.73 MiB |
| Single-image inference latency | 2.9634 ms |
| Batch-64 throughput | 5,931.95 images/second |
| Macro F1-score | 94.80% |

Fine-tuning improved classification performance without increasing the number of model parameters or architecture complexity.

Inference benchmarks were conducted on a Tesla T4 GPU using FP16 autocast, excluding preprocessing and data transfer.

## 3. Repository Structure

```text
Deep-Learning-Experiments/
│
├── 01_face_robustness/
│   ├── notebooks/
│   ├── src/
│   ├── tests/
│   ├── results/
│   └── requirements.txt
│
├── 02_cifar10_transfer_learning/
│   ├── notebooks/
│   ├── results/
│   ├── config.json
│   ├── environment.json
│   └── README.md
│
├── deliverables/
├── notebook_audit.csv
├── VERIFICATION.md
├── README.md
└── .gitignore
```

Each study contains its executed notebooks, experimental results, figures and relevant configuration files.

## 4. Technologies and Libraries

- Python
- PyTorch
- Torchvision
- ONNX Runtime
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- OpenCV
- Kaggle Notebooks
- NVIDIA Tesla T4 GPU

## 5. Reproducibility

The experiments were conducted using Kaggle notebooks. All ten notebooks contain recorded execution outputs, including evaluation metrics, tables and figures.

To reproduce the experiments, execute the notebooks sequentially within each study using the corresponding datasets, pretrained weights and cumulative experiment backups.

The notebooks retain their original Kaggle directory paths. Large datasets, model checkpoints and intermediate prediction files are stored separately from this repository.

## 6. Limitations

The face recognition study evaluates specific pretrained checkpoints under controlled image perturbations. Its results do not establish performance in real classroom attendance systems.

The CIFAR-10 study uses a single random seed. The final configuration combines several regularization techniques and a longer training duration, making it difficult to isolate their individual contributions.

The two studies address different research objectives. Face recognition robustness is evaluated using frozen pretrained models, while transfer learning and fine-tuning are investigated separately using CIFAR-10.

## 7. Conclusion

The face recognition experiments demonstrate that model robustness varies significantly depending on image quality and rotation conditions.

The transfer learning experiments demonstrate that appropriate fine-tuning and regularization can substantially improve classification accuracy while maintaining comparable inference efficiency.

The final ResNet-18 configuration achieved 94.81% independent test accuracy, representing an improvement of 10.78 percentage points over the frozen backbone.

## Authors

- Rayane Baghdad Jamai
- Yousra Baarbi

Al Akhawayn University, Ifrane, Morocco.
