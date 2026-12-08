# Pneumonia Classification using Convolutional Neural Networks (CNN)

A deep learning binary image classification pipeline built with **TensorFlow** and **Keras** to classify chest X-ray images into `NORMAL` and `PNEUMONIA` categories.

## Overview

Pneumonia detection from chest radiographs requires accurate feature extraction across subtle visual patterns. This project implements a custom 3-block Convolutional Neural Network trained on the Kaggle Chest X-Ray Pneumonia dataset, incorporating data augmentation, class imbalance handling, and dynamic learning rate callbacks to maximize generalization on unseen test radiographs.

## Dataset

- **Source:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) via `kagglehub`
- **Image Resolution:** Resized to `150 x 150` RGB (`(150, 150, 3)`)
- **Data Split:**
  - **Training Set:** 4,173 images (80% split with real-time augmentation)
  - **Validation Set:** 1,043 images (20% split, rescaled only)
  - **Test Set:** 624 images (234 `NORMAL`, 390 `PNEUMONIA`)

## Preprocessing & Augmentation

To prevent overfitting and account for natural variations in X-ray positioning, `ImageDataGenerator` applies the following transformations on the training split:
- **Rescaling:** Pixel normalization (`1./255`)
- **Rotation:** Up to `15°`
- **Zoom:** Up to `15%` (`0.15`)
- **Width & Height Shift:** Up to `10%` (`0.1`)
- **Horizontal Flip:** Enabled (`True`)

## Model Architecture

The sequential CNN consists of three convolutional blocks followed by regularization and dense classification layers (~4.83M trainable parameters):

| Layer Type | Output Shape | Parameters | Details |
| :--- | :--- | :--- | :--- |
| `InputLayer` | `(150, 150, 3)` | 0 | RGB Input |
| `Conv2D` + `MaxPooling2D` | `(74, 74, 32)` | 896 | 32 filters `(3x3)`, ReLU, Pool `(2x2)` |
| `Conv2D` + `MaxPooling2D` | `(36, 36, 64)` | 18,496 | 64 filters `(3x3)`, ReLU, Pool `(2x2)` |
| `Conv2D` + `MaxPooling2D` | `(17, 17, 128)` | 73,856 | 128 filters `(3x3)`, ReLU, Pool `(2x2)` |
| `Flatten` | `(36992)` | 0 | Feature vector flattening |
| `Dropout` | `(36992)` | 0 | Dropout rate: `0.5` |
| `Dense` | `(128)` | 4,735,104 | ReLU activation |
| `Dense` (Output) | `(1)` | 129 | Sigmoid activation (Binary output) |

## Training Strategy

- **Optimizer:** Adam (`initial learning_rate = 1e-4`)
- **Loss Function:** `binary_crossentropy`
- **Class Imbalance Handling:** Computed balanced class weights (`compute_class_weight='balanced'`) to prevent majority-class bias toward pneumonia samples.
- **Callbacks:**
  - `EarlyStopping`: Monitors `val_loss` with `patience=4`, automatically restoring best weights (restored from Epoch 4 with `val_accuracy: 91.95%`, `val_loss: 0.1934`).
  - `ReduceLROnPlateau`: Halves the learning rate (`factor=0.5`, `min_lr=1e-6`) if `val_loss` plateaus for 2 epochs.

## Evaluation Results

Evaluated on **624 unseen test images**, the model achieved an overall accuracy of **87%**:

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **NORMAL** | 0.83 | 0.81 | 0.82 | 234 |
| **PNEUMONIA** | 0.89 | 0.90 | 0.89 | 390 |
| **Accuracy** | — | — | **0.87** | **624** |
| **Macro Avg** | 0.86 | 0.86 | 0.86 | 624 |
| **Weighted Avg** | 0.87 | 0.87 | 0.87 | 624 |

### Confusion Matrix

```text
                 Predicted NORMAL   Predicted PNEUMONIA
Actual NORMAL          189                  45
Actual PNEUMONIA        38                 352
