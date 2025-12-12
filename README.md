# ResNet-Explainability-Lab


## Overview

This repository demonstrates core model explainability and interpretability techniques applied to a pretrained ResNet50 on ImageNet. The focus is not accuracy or training, but understanding *what the network sees*, *what activates specific filters*, *why it predicts a class*, and *how fragile the prediction is*.

The code is written as an experimental notebook-style pipeline and covers four major interpretability axes:

* Internal representations
* Filter-level semantics
* Class-discriminative explanations
* Adversarial sensitivity

## Techniques Implemented

### 1. Feature Map Visualization

Extracts and visualizes intermediate convolutional activations using forward hooks. This shows how early layers respond to edges, textures, and low-level patterns.

### 2. Activation Maximization

Optimizes an input image to maximally activate a chosen convolutional filter. This reveals what visual pattern a specific filter has learned.

### 3. Grad-CAM (Gradient-weighted Class Activation Mapping)

Generates class-specific heatmaps highlighting spatial regions that most influence the final prediction.

### 4. FGSM Adversarial Attack

Applies a Fast Gradient Sign Method perturbation to demonstrate how small, structured noise can flip a model’s prediction.

## Model

* Architecture: ResNet50
* Weights: ImageNet pretrained (torchvision)
* Framework: PyTorch

## Dependencies

* Python 3.x
* PyTorch
* torchvision
* matplotlib
* numpy
* PIL
* opencv-python

## How to Run

1. Place an input image (e.g., `dog.jpeg`) in the working directory.
2. Run the notebook or script sequentially.
3. Visual outputs are rendered inline for all techniques.

## Learning Outcomes

* Understand internal CNN representations
* Interpret convolutional filters
* Explain model decisions visually
* Observe adversarial vulnerability in deep networks


