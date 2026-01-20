# BioInfo - Vision Transformer Implementation

A PyTorch implementation of Vision Transformer (ViT) architecture for bioinformatics applications.

## Overview

This project implements a complete Vision Transformer model, including:
- **Multi-Head Self-Attention (MSA)**: Core attention mechanism with multiple parallel attention heads
- **ViT Layer**: Transformer layer combining attention and MLP with layer normalization and residual connections
- **Vision Transformer (ViT)**: Full ViT model for image classification tasks

## Features

- Multi-head self-attention mechanism
- Transformer encoder layers with residual connections
- Layer normalization and dropout for regularization
- GELU activation functions
- GPU support (CUDA)

## Requirements

- PyTorch
- CUDA (optional, for GPU acceleration)

## Files

- `lab_bioinfo.py`: Main implementation file containing MSA, ViTLayer, and ViT classes
- `img/`: Directory for storing images or related assets

## Usage

```python
import torch
from lab_bioinfo import ViT

# Initialize a Vision Transformer
model = ViT(
    patch_dim=16,           # Patch size
    image_dim=224,          # Image size
    num_layers=12,          # Number of transformer layers
    num_heads=12,           # Number of attention heads
    embed_dim=768,          # Embedding dimension
    mlp_hidden_dim=3072,    # MLP hidden dimension
    num_classes=1000,       # Number of output classes
    dropout=0.1             # Dropout rate
)

# Forward pass
images = torch.randn(2, 3, 224, 224)  # Batch of 2 images
output = model(images)
```

## Architecture Components

### Multi-Head Self-Attention (MSA)
Computes attention across multiple representation subspaces simultaneously, allowing the model to attend to different types of information.

### ViT Layer
Combines multi-head attention with a feed-forward network, includes layer normalization and residual connections for better training stability.

### Vision Transformer (ViT)
Full transformer model that processes image patches as sequences, enabling classification and other vision tasks.

## Notes

- Currently configured to use CUDA (`device = 'cuda'`)
- Modify `device` variable to use CPU if CUDA is not available
