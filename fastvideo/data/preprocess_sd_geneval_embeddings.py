# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]


import argparse
import json
import os
import re

import torch
import torch.distributed as dist
from diffusers import StableDiffusion3Pipeline
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


def contains_chinese(text):
    return bool(re.search(r"[\u4e00-\u9fff]", text))


class T5dataset(Dataset):
    def __init__(
        self,
        txt_path,
    ):
        self.txt_path = txt_path
        with open(self.txt_path, "r", encoding="utf-8") as f:
            self.train_dataset = [
                line for line in f.read().splitlines() if not contains_chinese(line)
            ][:50000]

    def __getitem__(self, idx):
        data_item = self.train_dataset[idx]
        data_item = json.loads(data_item)
        filename = str(idx)
        return dict(data_item=data_item, filename=filename)

    def __len__(self):
        return len(self.train_dataset)


def collate_fn(batch):
    data_item = [item["data_item"] for item in batch]
    filename = [item["filename"] for item in batch]
    return dict(data_item=data_item, filename=filename)


def main(args):
    local_rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    print("world_size", world_size, "local rank", local_rank)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", init_method="env://", world_size=world_size, rank=local_rank
        )

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "prompt_embed"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "negative_prompt_embeds"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "pooled_prompt_embeds"), exist_ok=True)
    os.makedirs(
        os.path.join(args.output_dir, "negative_pooled_prompt_embeds"), exist_ok=True
    )

    latents_txt_path = args.prompt_path
    train_dataset = T5dataset(latents_txt_path)
    sampler = DistributedSampler(
        train_dataset, rank=local_rank, num_replicas=world_size, shuffle=True
    )
    train_dataloader = DataLoader(
        train_dataset,
        sampler=sampler,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        collate_fn=collate_fn,
    )
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16
    ).to(device)

    json_data = []
    for _, data in tqdm(enumerate(train_dataloader), disable=local_rank != 0):
        try:
            with torch.inference_mode():
                for idx, video_name in enumerate(data["filename"]):
                    (
                        prompt_embeds,
                        negative_prompt_embeds,
                        pooled_prompt_embeds,
                        negative_pooled_prompt_embeds,
                    ) = pipe.encode_prompt(
                        prompt=data["data_item"][idx]["prompt"],
                        prompt_2=data["data_item"][idx]["prompt"],
                        prompt_3=data["data_item"][idx]["prompt"],
                    )
                    prompt_embed_path = os.path.join(
                        args.output_dir, "prompt_embed", video_name + ".pt"
                    )
                    negative_prompt_embeds_path = os.path.join(
                        args.output_dir, "negative_prompt_embeds", video_name + ".pt"
                    )
                    pooled_prompt_embeds_path = os.path.join(
                        args.output_dir, "pooled_prompt_embeds", video_name + ".pt"
                    )
                    negative_pooled_prompt_embeds_path = os.path.join(
                        args.output_dir,
                        "negative_pooled_prompt_embeds",
                        video_name + ".pt",
                    )

                    torch.save(prompt_embeds[idx], prompt_embed_path)
                    torch.save(negative_prompt_embeds[idx], negative_prompt_embeds_path)
                    torch.save(pooled_prompt_embeds[idx], pooled_prompt_embeds_path)
                    torch.save(
                        negative_pooled_prompt_embeds[idx],
                        negative_pooled_prompt_embeds_path,
                    )
                    item = {}
                    item["prompt_embed_path"] = video_name + ".pt"
                    item["negative_prompt_embeds_path"] = video_name + ".pt"
                    item["pooled_prompt_embeds_path"] = video_name + ".pt"
                    item["negative_pooled_prompt_embeds_path"] = video_name + ".pt"
                    item["caption"] = data["data_item"][idx]["prompt"]
                    item["metadata"] = data["data_item"][idx]
                    json_data.append(item)
        except Exception as e:
            print(f"Rank {local_rank} Error: {repr(e)}")
            dist.barrier()
            raise
    dist.barrier()
    local_data = json_data
    gathered_data = [None] * world_size
    dist.all_gather_object(gathered_data, local_data)
    if local_rank == 0:
        all_json_data = [item for sublist in gathered_data for item in sublist]
        with open(os.path.join(args.output_dir, "prompt.json"), "w") as f:
            json.dump(all_json_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="data/mochi")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=1,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--prompt_path", type=str, default="./empty.txt")
    args = parser.parse_args()
    main(args)
