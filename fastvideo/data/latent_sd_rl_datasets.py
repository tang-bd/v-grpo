# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import json
import os

import torch
from torch.utils.data import Dataset


class LatentDataset(Dataset):
    def __init__(self, json_path, geneval=False):
        self.json_path = json_path
        self.dataset_dir_path = os.path.dirname(json_path)
        self.prompt_embed_dir = os.path.join(self.dataset_dir_path, "prompt_embed")
        self.negative_prompt_embeds_dir = os.path.join(
            self.dataset_dir_path, "negative_prompt_embeds"
        )
        self.pooled_prompt_embeds_dir = os.path.join(
            self.dataset_dir_path, "pooled_prompt_embeds"
        )
        self.negative_pooled_prompt_embeds_dir = os.path.join(
            self.dataset_dir_path, "negative_pooled_prompt_embeds"
        )
        with open(self.json_path, "r") as f:
            self.data_anno = json.load(f)
        self.geneval = geneval

    def __getitem__(self, idx):
        prompt_embed_file = self.data_anno[idx]["prompt_embed_path"]
        negative_prompt_embeds_file = self.data_anno[idx]["negative_prompt_embeds_path"]
        pooled_prompt_embeds_file = self.data_anno[idx]["pooled_prompt_embeds_path"]
        negative_pooled_prompt_embeds_file = self.data_anno[idx][
            "negative_pooled_prompt_embeds_path"
        ]
        prompt_embed = torch.load(
            os.path.join(self.prompt_embed_dir, prompt_embed_file),
            map_location="cpu",
            weights_only=True,
        )
        negative_prompt_embeds = torch.load(
            os.path.join(self.negative_prompt_embeds_dir, negative_prompt_embeds_file),
            map_location="cpu",
            weights_only=True,
        )
        pooled_prompt_embeds = torch.load(
            os.path.join(self.pooled_prompt_embeds_dir, pooled_prompt_embeds_file),
            map_location="cpu",
            weights_only=True,
        )
        negative_pooled_prompt_embeds = torch.load(
            os.path.join(
                self.negative_pooled_prompt_embeds_dir,
                negative_pooled_prompt_embeds_file,
            ),
            map_location="cpu",
            weights_only=True,
        )

        return (
            prompt_embed,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
            self.data_anno[idx]["caption"],
            self.data_anno[idx]["metadata"] if self.geneval else None,
        )

    def __len__(self):
        return len(self.data_anno)


def latent_collate_function(batch):
    (
        prompt_embeds,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
        caption,
        metadata,
    ) = zip(*batch)
    prompt_embeds = torch.stack(prompt_embeds, dim=0)
    negative_prompt_embeds = torch.stack(negative_prompt_embeds, dim=0)
    pooled_prompt_embeds = torch.stack(pooled_prompt_embeds, dim=0)
    negative_pooled_prompt_embeds = torch.stack(negative_pooled_prompt_embeds, dim=0)
    return (
        prompt_embeds,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
        caption,
        metadata,
    )
