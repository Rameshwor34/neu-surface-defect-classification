# NEU Surface Defect Classification

A deep learning project for classifying steel surface defects using the **NEU Surface Defect Dataset** and **PyTorch**. The project starts with neural-network fundamentals and gradually develops a CNN-based classification pipeline with augmentation, normalization, regularization, learning-rate scheduling, and hyperparameter optimization.

## Defect Classes

The model classifies six types of steel surface defects:

* Crazing
* Inclusion
* Patches
* Pitted Surface
* Rolled-in Scale
* Scratches

## Project Overview

### Part 0 — Neural Network Foundations

The project first examines the fundamentals behind neural-network training:

* Implemented a 2-layer neural network using `nn.Module`
* Compared **ReLU and Sigmoid** activation functions
* Compared **CrossEntropyLoss and MSELoss**
* Compared **SGD, SGD + Momentum, and Adam**
* Measured GPU memory usage for different optimizers
* Investigated Batch Normalization for training stability

### Part A — CNN Classification

A CNN was then developed for six-class steel defect classification.

The pipeline includes:

* NEU dataset loading using `ImageFolder` and `DataLoader`
* Image normalization
* Custom CNN architecture using convolution, ReLU, max pooling, and linear layers
* 15-epoch PyTorch training loop
* Training and validation loss/accuracy analysis
* Confusion matrix and per-class F1-score evaluation
* Analysis of commonly confused defect types

The baseline CNN achieved approximately **85.56% validation accuracy**.

### Part B — Improving Generalization

Real manufacturing environments are not perfectly controlled. Defects can appear at different positions, orientations, and under different conditions.

To improve robustness, the project investigates:

* Random horizontal flipping
* Random rotation
* Random cropping
* Batch Normalization
* Dropout

The baseline and improved configurations are compared using validation accuracy and loss curves.

### Part C — Hyperparameter Optimization

The CNN is further optimized using several approaches.

**Grid Search**

Tested combinations of:

* Learning rate: `0.001`, `0.01`
* Batch size: `16`, `32`

**Learning-Rate Scheduling**

Applied `StepLR` with:

* Step size: `5` epochs
* Gamma: `0.5`

**Optuna Bayesian Optimization**

Searched over:

* Learning rate: `1e-4` to `1e-1`
* Batch size: `8` to `64`

Optuna found a configuration with **91.94% validation accuracy**, substantially improving over the **71.39%** best result from the grid search.

## Technologies

* Python
* PyTorch
* Torchvision
* Scikit-learn
* NumPy
* Matplotlib
* Optuna
* CUDA

## Results

The experiments demonstrate how model architecture, activation functions, loss functions, optimizers, data augmentation, normalization, regularization, learning-rate scheduling, and hyperparameter optimization affect CNN performance.

The project follows a practical progression:

**Neural Network Fundamentals → CNN → Data Augmentation & Regularization → Learning-Rate Scheduling → Hyperparameter Optimization**

This provides a hands-on study of how a basic image classifier can be systematically improved for a real-world manufacturing defect-classification problem.

## Running the Project

Clone the repository and activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run individual experiments from the project root, for example:

```powershell
python ".\experiments\part_a\part_a_4_training.py"
```

Generated models, metrics, and graphs are stored in the `results/` directory.

## Repository Structure

```text
NEU-Surface-Defect-Classification/
├── data/
├── experiments/
├── results/
├── src/
├── requirements.txt
└── README.md
```

## Purpose

This project was developed as a practical exploration of **deep learning for automated steel surface inspection**, with emphasis on understanding not only model accuracy but also the effect of training strategies and hyperparameter choices on real-world performance.
