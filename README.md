# MicroLens 1M Multi-ModalCTR Recommendation System

A sophisticated recommendation system solution for the MicroLens 1M Multi-ModalCTR competition, achieving a validation AUC of 0.9169. This project combines visual and textual embeddings with a custom Deep Interest Network (DIN) model to predict user interactions.

## Features

- Multi-modal embedding fusion using CLIP (visual) and BERT (textual) embeddings
- Custom Deep Interest Network (DIN) with attention mechanism
- Efficient embedding generation and preprocessing pipeline
- Complete training and evaluation pipeline with AUC scoring
- High-performance model achieving 0.9169 validation AUC

## Architecture Overview

The system combines multiple approaches:

1. **Embedding Generation:**
   - BERT embeddings for textual features
   - CLIP embeddings for visual features
   - Fast fusion technique combining both modalities (alpha=0.55)
   - PCA regularization for dimensionality reduction (128 dimensions)

2. **Recommendation Model:**
   - Custom DIN (Deep Interest Network) with attention mechanism
   - Attention weights to find important historical items
   - Deep tower with Dice activation functions
   - Side features (likes level, views level) integration

## Prerequisites

- Python 3.8+
- PyTorch
- Hugging Face transformers
- Polars
- scikit-learn
- open_clip_torch

## Installation

1. Clone this repository
2. Install requirements:
   ```
   pip install -r requirements.txt
   ```

## Usage

The main notebook `Task1&2 (1).ipynb` contains the complete pipeline:

1. **Embedding Generation Phase:**
   - Load and process item features (textual and visual)
   - Extract CLIP embeddings for images
   - Fuse BERT and CLIP embeddings
   - Apply regularization and save processed embeddings

2. **Model Training Phase:**
   - Load generated 128-dim embeddings
   - Initialize CUSTOM DIN model with attention mechanism
   - Train on train.parquet dataset
   - Validate on valid.parquet dataset
   - Generate predictions on test.parquet dataset

## Results

- **Validation AUC:** 0.9169
- **Best Model:** Saved with highest validation performance
- **Submission File:** Generated CSV with predictions for test set

## Key Design Choices

1. **Multi-Modal Fusion:** Combined textual and visual features using weighted fusion with alpha=0.55
2. **Attention Mechanism:** Used DIN-style attention to weight historical items based on relevance to target item
3. **Efficient Processing:** Applied PCA regularization to reduce dimensions while maintaining information
4. **Custom Architecture:** Built a specialized DIN model with Dice activation functions for better performance

## Technologies Used

- PyTorch for deep learning
- Hugging Face transformers for BERT embeddings
- OpenCLIP for visual embeddings
- Polars for fast data processing
- scikit-learn for preprocessing
- Custom DIN architecture with attention



