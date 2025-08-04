# Speech Emotion Recognition Using RAVDESS Dataset

## Overview

This project implements a Speech Emotion Recognition system to classify emotions from audio recordings. The system leverages a Convolutional Neural Network (CNN) architecture to identify **8 distinct emotions**:
**neutral, calm, happy, sad, angry, fearful, disgust and surprised**

## Dataset

The project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset, which contains audio recordings of actors expressing different emotions.

### Structure

- **Training data**: Actors 1–19 (`Actor_01` to `Actor_19`)
- **Test data**: Actors 20–24 (`Actor_20` to `Actor_24`)

### Features

- Audio files are in **.wav** **format**
- File naming convention:
  `03-01-[emotion]-[intensity]-[statement]-[repetition]-[actor].wav`

#### Emotion Codes (3rd part of filename):

- `01`: neutral
- `02`: calm
- `03`: happy
- `04`: sad
- `05`: angry
- `06`: fear
- `07`: disgust
- `08`: surprised

## CNN Model Architecture

### Feature Extraction Layers

- **Input**: 3-channel mel-spectrogram representation of audio
- **Initial Convolution**: 7×7 kernels with BatchNorm and ReLU activation

### Depthwise Separable Convolution Blocks:

- **Block 1**: Depthwise + Pointwise convolutions (64→128 channels)
- **Block 2**: Depthwise + Pointwise convolutions (128→256 channels)
- **Block 3**: Depthwise + Pointwise convolutions (256→512 channels)
- **Global Average Pooling**: Reduces spatial dimensions to 1×1

### Classifier

- **Fully Connected Layers**: 512 → 256 → 8 units
- **Dropout**: 50% 
- **Output**: 8 classes corresponding to the 8 emotions


## Results

### Test Set (Actors 20–24):

- **Per-Emotion Performance**: Detailed precision, recall and F1 scores for each emotion
- **Confusion Matrix**: Visualization showing common misclassifications
- **Per-Actor Analysis**: Shows performance variation due to speaking styles

## Project Structure

- `cnn-final.ipynb`: CNN implementation and training
- `Evaluation_Test_Data.ipynb`: Test dataset evaluation and metrics
- `confusion_matrix.png`: Confusion matrix visualization
- `test_results.csv`: Classification results on test data


