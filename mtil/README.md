# Multi-domain task-incremental Spectral MoE

This release contains the image and text encoders, spectral experts, top-k router, historical statistics, and dynamic consistency projection (DCP). Data preparation, training, benchmark evaluation, and trained Spectral MoE weights are outside the scope of this release.

## Run a forward pass

Run these commands from the repository root in a Python 3.9 environment.

```sh
python -m pip install -r mtil/requirements.txt
python -m mtil.forward
```

The example uses a small randomly initialized model on CPU. Two images and three tokenized prompts produce logits with shapes `(2, 3)` and `(3, 2)`.

## Load a CLIP backbone

```python
from mtil.clip import load
from mtil.model_config import SpectralConfig

model, _, preprocess = load("ViT-B/16", device="cpu", jit=False, args=SpectralConfig())
```

This call downloads the OpenAI backbone on first use. The spectral expert coefficients start at zero. Set `is_train=False` in the model configuration for an inference call with the shared spectral router.

The frequency masks and inverse Fourier transform are implemented in [adapter.py](clip/adapter.py). The encoder blocks, routing and DCP are implemented in [model.py](clip/model.py). The CLIP integration builds on [OpenAI CLIP](https://github.com/openai/CLIP) and [MoE-Adapters4CL](https://github.com/JiazuoYu/MoE-Adapters4CL).
