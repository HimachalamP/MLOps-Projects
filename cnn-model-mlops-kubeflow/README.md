# CIFAR-10 Classification with Kubeflow Pipelines (KFP v2)

An end-to-end machine learning pipeline built with **Kubeflow Pipelines (KFP v2)** and **TensorFlow/Keras** to train and evaluate a Convolutional Neural Network (CNN) on the CIFAR-10 image dataset.

## Pipeline Architecture

The workflow consists of three modular containerized components:

1. **`load-and-preprocess`**: Downloads the CIFAR-10 dataset, slices a memory-efficient `uint8` subset (10,000 train / 2,000 test images) to fit low-RAM Kubernetes nodes, and saves them as KFP `Dataset` artifacts.
2. **`train-model`**: Normalizes pixel values to `[0, 1]`, trains a 2-layer CNN using Adam and sparse categorical cross-entropy, and exports a `.keras` `Model` artifact.
3. **`evaluate-model`**: Evaluates the trained model against the test dataset and logs `test_loss` and `test_accuracy` to the Kubeflow UI (`Metrics` artifact).

## Project Structure

```text
.
├── cnn-model.py             # KFP v2 component definitions and pipeline compiler
├── cifar10_pipeline.yaml    # Compiled Kubeflow pipeline specification
├── README.md
└── Test_Resultss			 # Output
```

## Prerequisites
• Python 3.9+
• Access to a running Kubeflow Pipelines (v2) cluster
• kfp SDK (>= 2.0.0)

## Build and Run

### 1. Install Dependencies
```bash
pip install "kfp>=2.0.0"
```

### 2. Compile the Pipeline
Generate the cifar10_pipeline.yaml file from the Python script:
```bash
python cnn-model.py
```

### 3. Run on Kubeflow
1. Open the Kubeflow Central Dashboard and go to Pipelines.
2. Click + Upload pipeline and select cifar10_pipeline.yaml.
3. Click Create run, optionally adjust hyperparameters (epochs, batch_size), and click Start.

