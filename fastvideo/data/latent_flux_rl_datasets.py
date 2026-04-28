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
        self.pooled_prompt_embeds_dir = os.path.join(
            self.dataset_dir_path, "pooled_prompt_embeds"
        )
        self.text_ids_dir = os.path.join(self.dataset_dir_path, "text_ids")
        with open(self.json_path, "r") as f:
            self.data_anno = json.load(f)
        self.geneval = geneval

    def __getitem__(self, idx):
        prompt_embed_file = self.data_anno[idx]["prompt_embed_path"]
        pooled_prompt_embeds_file = self.data_anno[idx]["pooled_prompt_embeds_path"]
        text_ids_file = self.data_anno[idx]["text_ids"]
        prompt_embed = torch.load(
            os.path.join(self.prompt_embed_dir, prompt_embed_file),
            map_location="cpu",
            weights_only=True,
        )
        pooled_prompt_embeds = torch.load(
            os.path.join(self.pooled_prompt_embeds_dir, pooled_prompt_embeds_file),
            map_location="cpu",
            weights_only=True,
        )
        text_ids = torch.load(
            os.path.join(self.text_ids_dir, text_ids_file),
            map_location="cpu",
            weights_only=True,
        )
        metadata = self.data_anno[idx].get("metadata") if self.geneval else None
        return (
            prompt_embed,
            pooled_prompt_embeds,
            text_ids,
            self.data_anno[idx]["caption"],
            metadata,
        )

    def __len__(self):
        return len(self.data_anno)


def latent_collate_function(batch):
    prompt_embeds, pooled_prompt_embeds, text_ids, caption, metadata = zip(*batch)
    prompt_embeds = torch.stack(prompt_embeds, dim=0)
    pooled_prompt_embeds = torch.stack(pooled_prompt_embeds, dim=0)
    text_ids = torch.stack(text_ids, dim=0)
    return prompt_embeds, pooled_prompt_embeds, text_ids, caption, metadata
