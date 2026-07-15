# Comparative Study: Investigating the Degradation Problem in Deep CNNs via Custom Residual Visual Networks

A rigorous empirical evaluation mapping performance vectors between sequential plain Convolutional Neural Networks (CNNs) and deep Residual Networks (ResNets) on the classic ImageNet-proxied CIFAR-10 database.

## 📌 Project Overview
This repository provides a self-contained, high-performance optimization pipeline designed to analyze and document the structural differences behind the architectural saturation threshold known as the **degradation problem**. 

Rather than importing pre-configured model parameters from black-box libraries, this study explicitly designs a parameter-free, identity-mapping skip connection matrix architecture from scratch using pure PyTorch tensors.

---

## 🛠️ Key Architectural Details

### 1. Model 1: Plain CNN Baseline
A standard sequential convolutional framework mapping features across isolated structural intervals.
* **Feature Layers:** Stacked $3 \times 3$ standard 2D spatial convolutions coupled tightly with Batch Normalization (BN) grids and Rectified Linear Units (ReLU).
* **Dimensional Vector Reduction:** Relies exclusively on downsampling convolutional layers utilizing a stride of 2 to reduce layout resolution.

### 2. Model 2: Custom ResNet Architecture
An optimized network mapping configurations via explicit parallel tensor channels.
* **Custom Residual Block:** Dynamically routes identity mappings across parallel calculation blocks via shortcut logic fields.
* **Projection Logic Matrix:** Integrates custom $1 \times 1$ convolutional routing pathways to seamlessly scale channel matrices when downsampling structural thresholds are reached.

---

## 🔬 Experimental Setup & Hyperparameters
To guarantee an absolute, fair comparative baseline between the experimental structures, both model modules share identical pipeline runtime properties:

* **Target Dataset:** Authentic CIFAR-10 Archive (10 target validation classification outputs)
* **Batch Initialization Volume:** 128 elements per training iteration
* **Global Optimization Function:** Stochastic Gradient Descent (SGD) with a momentum factor of 0.9 and an explicit weight decay coefficient of $5 \times 10^{-4}$
* **Base Optimization Floor:** Initial Learning Rate of 0.1
* **Training Epoch Bounds:** 10 Optimization Loops

---

## 🚀 Execution Instructions

### Prerequisites
Ensure your local Python runtime environment includes the necessary scientific and layout visualization frameworks:

```bash
pip install torch torchvision matplotlib numpy
```

### Running the Comparative Pipeline Framework
Execute the self-contained monitoring engine directly via your terminal prompt:

```bash
python cnn_resnet_comparative_study.py
```
*Note: If your local runtime pathway encounters pathing conflicts or utilizes dual version variables, run using explicit environment routing overrides.*

---

## 📊 Deliverable Outputs & Generated Visual Assets
Upon successful execution completion, the training tracking loop automatically serializes system metrics and saves the following analytical assets straight into your project working root folder:

1. **`metrics_comparison.png`**: High-resolution validation curves plotting Cross-Entropy Loss optimization trends and Classification Accuracy scaling metrics side-by-side.
2. **`confusion_matrix_Plain_CNN.png`**: Class-by-class pixel annotation mapping showing prediction strengths and misclassifications for the baseline plain sequential setup.
3. **`confusion_matrix_ResNet_CNN.png`**: Diagnostic layout validating error drops, showing how identity skip shortcuts protect the model from optimization plateauing walls.
