"""Run a small, randomly initialized image-text model on CPU."""

import torch

from .clip import tokenize
from .clip.model import CLIP
from .model_config import SpectralConfig


@torch.no_grad()
def main():
    torch.manual_seed(7)
    config = SpectralConfig(experts_num=4, topk=2, spectral_n_frequency=16)
    model = CLIP(
        embed_dim=32,
        image_resolution=32,
        vision_layers=1,
        vision_width=64,
        vision_patch_size=16,
        context_length=16,
        vocab_size=49408,
        transformer_width=64,
        transformer_heads=1,
        transformer_layers=1,
        args=config,
    ).eval()

    images = torch.randn(2, 3, 32, 32)
    tokens = tokenize(["a dog", "a car", "a tree"], context_length=16)
    image_logits, text_logits = model(images, tokens, taskid=0, is_train=False)
    print("Image-to-text logits shape", tuple(image_logits.shape))
    print("Text-to-image logits shape", tuple(text_logits.shape))


if __name__ == "__main__":
    main()
