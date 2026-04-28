# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import os
from typing import List

import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class _AestheticMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    @torch.no_grad()
    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        return self.layers(embed)


class AestheticRewardModel(torch.nn.Module):
    """
    Aesthetic score model migrated from DiffusionNFT/flow_grpo.aesthetic_scorer.AestheticScorer.

    It uses CLIP (openai/clip-vit-large-patch14) to extract image embeddings and a small MLP
    (pretrained on aesthetic labels) to predict a scalar aesthetic score per image.
    """

    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        ckpt_path: str = None,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(
            self.device
        )
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

        self.mlp = _AestheticMLP().to(self.device)

        if ckpt_path is None:
            ckpt_path = os.environ.get("AESTHETIC_CKPT_PATH", "")

        if not ckpt_path:
            raise ValueError(
                "AestheticRewardModel requires a checkpoint path. "
                "Please set --aesthetic_ckpt_path or environment variable AESTHETIC_CKPT_PATH."
            )

        state_dict = torch.load(ckpt_path, map_location="cpu")
        self.mlp.load_state_dict(state_dict)
        self.eval()

    @torch.no_grad()
    def __call__(self, images: List[Image.Image]) -> List[float]:
        """
        images: list of PIL.Image.Image
        returns: list of float scores, one per image
        """
        if len(images) == 0:
            return []

        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.dtype).to(self.device) for k, v in inputs.items()}

        embed = self.clip.get_image_features(**inputs)
        embed = embed / torch.linalg.vector_norm(embed, dim=-1, keepdim=True)

        scores = self.mlp(embed).squeeze(1)
        return scores.detach().cpu().tolist()
