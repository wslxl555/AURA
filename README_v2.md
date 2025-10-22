# AURA Setup Guide

## Environment Setup

Alwayd load required modules:
```bash
module load StdEnv/2023 python/3.10.13 gcc/12.3 opencv/4.10.0
source venv/bin/activate
```

## Virtual Environment

Create and activate a new virtual environment:
```bash
rm -rf venv
python3.10 -m venv venv
source venv/bin/activate
```

## Package Installation

### Core Dependencies
First, upgrade pip and install numpy separately to avoid conflicts:
```bash
pip install --upgrade pip setuptools wheel
pip install --only-binary=:all: "numpy==1.24.4"
```

Then install the main dependencies with binary-only packages:
```bash
pip install --only-binary=:all: "pydantic<2.20" langchain-core langgraph smolagents transformers torch pillow matplotlib python-dotenv requests tqdm accelerate sentencepiece safetensors protobuf scikit-learn scipy gradio einops bitsandbytes diffusers torchvision torchxrayvision scikit-image
```

### Project Installation
Install the project in editable mode:
```bash
pip install -e ".[cluster]" --no-deps
```

### Additional Dependencies
Install remaining dependencies:
```bash
pip install --only-binary=:all: "pydantic<2.20" langchain-core langgraph langgraph-supervisor langchain-openai
```

## Running Tests

```bash
# Test VQA
python 

# Test report generation

# Test grounded report generation

# Test segmentation and masking

# Test counterfactuals

# Test difference map analysis


```

## Troubleshooting

### Numpy Import Error
If you encounter "numpy.core.multiarray failed to import" error, try the following:

1. **Clean reinstall of numpy**:
```bash
pip uninstall numpy -y
pip cache purge
pip install --only-binary=:all: "numpy==1.24.4"
```

2. **If the issue persists, recreate the virtual environment**:
```bash
deactivate
rm -rf venv
python3.10 -m venv venv
source venv/bin/activate
```
Then follow the installation steps again from the beginning.
