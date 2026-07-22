# FashionMNIST Image Classification using CNN (PyTorch)

A Convolutional Neural Network (CNN) built with **PyTorch** to classify clothing images from the **FashionMNIST** dataset. This project demonstrates the complete deep learning workflow—from data loading and visualization to model training, evaluation, and performance analysis.

---

## Overview

FashionMNIST is a benchmark computer vision dataset consisting of grayscale images of clothing items. This project implements a custom CNN architecture with convolutional, ReLU activation, and max-pooling layers to classify images into one of ten fashion categories.

The project serves as an excellent introduction to **Convolutional Neural Networks (CNNs)** and image classification using PyTorch.

---

## Features

- FashionMNIST dataset loading using TorchVision
- Data visualization with Matplotlib
- PyTorch DataLoader pipeline
- Custom CNN architecture
- Convolution + ReLU + MaxPooling layers
- CrossEntropy Loss
- SGD Optimizer
- Training and evaluation loops
- Accuracy calculation
- Training time measurement

---

## Dataset

This project uses the **FashionMNIST** dataset available through TorchVision.

### Dataset Statistics

- **Training Images:** 60,000
- **Test Images:** 10,000
- **Image Size:** 28 × 28 pixels
- **Color Channels:** 1 (Grayscale)
- **Number of Classes:** 10

### Classes

| Label | Class |
|-------|-------|
| 0 | T-shirt/Top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle Boot |

---

## Project Workflow

```
FashionMNIST Dataset
        │
        ▼
Data Visualization
        │
        ▼
DataLoader
        │
        ▼
Convolution Layer
        │
        ▼
ReLU Activation
        │
        ▼
Max Pooling
        │
        ▼
Convolution Layer
        │
        ▼
ReLU Activation
        │
        ▼
Max Pooling
        │
        ▼
Flatten
        │
        ▼
Fully Connected Layer
        │
        ▼
Predicted Clothing Class
```

---

## CNN Architecture

```
Input Image (1 × 28 × 28)
        │
        ▼
Conv2D (1 → 10)
        │
ReLU
        │
Conv2D (10 → 10)
        │
ReLU
        │
MaxPool2D
        │
        ▼
Conv2D (10 → 10)
        │
ReLU
        │
Conv2D (10 → 10)
        │
ReLU
        │
MaxPool2D
        │
        ▼
Flatten
        │
        ▼
Linear Layer
        │
        ▼
10 Output Classes
```

---

## Technologies Used

- Python
- PyTorch
- TorchVision
- Matplotlib
- tqdm

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/fashionmnist-cnn-pytorch.git

cd fashionmnist-cnn-pytorch
```

Install dependencies:

```bash
pip install torch torchvision matplotlib tqdm
```

---

## Training

Run the notebook or Python script.

The training pipeline performs the following steps:

1. Download the FashionMNIST dataset
2. Visualize sample images
3. Create DataLoaders
4. Build the CNN model
5. Train for multiple epochs
6. Evaluate on the test dataset
7. Measure training time

---

## Model Hyperparameters

| Parameter | Value |
|-----------|------:|
| Optimizer | SGD |
| Learning Rate | 0.1 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 32 |
| Epochs | 3 |
| Hidden Channels | 10 |

---

## Training Metrics

During training, the model reports:

- Training Loss
- Training Accuracy
- Test Loss
- Test Accuracy
- Total Training Time

Example output:

```text
Epoch: 1
---------
Train loss: 0.42 | Train accuracy: 84.63%
Test loss: 0.35 | Test accuracy: 87.11%
```

> *Results may vary depending on hardware, random initialization, and training configuration.*

---

## Repository Structure

```
.
├── FashionMNIST_CNN.ipynb
├── README.md
├── data/
└── requirements.txt
```

---

## Future Improvements

- GPU (CUDA) support
- Learning Rate Scheduler
- Adam Optimizer
- Batch Normalization
- Dropout Regularization
- Data Augmentation
- Model Checkpointing
- TensorBoard Integration
- Confusion Matrix Visualization
- Precision, Recall & F1 Score
- Transfer Learning with ResNet

---

## Learning Outcomes

This project demonstrates:

- Image Classification with CNNs
- PyTorch Model Development
- Convolutional Neural Networks
- Data Loading using TorchVision
- Batch Training with DataLoader
- Model Evaluation
- Accuracy Calculation
- Deep Learning Workflow
- Computer Vision Fundamentals

---

## Acknowledgements

- **PyTorch**
- **TorchVision**
- **FashionMNIST Dataset**
- **Matplotlib**

---

## Author

**Your Name**

If you found this project helpful, consider giving it a ⭐ on GitHub!
