# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import argparse
import json
import os

import torch
from accelerate import PartialState
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from tqdm import tqdm


@torch.no_grad()
def generate(args):
    with open(args.metadata_file) as fp:
        metadatas = [json.loads(line) for line in fp]

    distributed_state = PartialState()
    with distributed_state.split_between_processes(
        list(enumerate(metadatas))
    ) as samples:
        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.base_model_path, torch_dtype=torch.bfloat16
        ).to("cuda")
        if args.use_lora:
            from fastvideo.utils.common import LORA_TARGET_MODULES

            lora_config = LoraConfig(
                r=32,
                lora_alpha=64,
                init_lora_weights="gaussian",
                target_modules=LORA_TARGET_MODULES,
            )
            pipe.transformer = get_peft_model(pipe.transformer, lora_config)
        model_state_dict = load_file(args.checkpoint_path)
        pipe.transformer.load_state_dict(model_state_dict, strict=True)

        for index, metadata in tqdm(samples):
            outpath = os.path.join(args.output_dir, f"{index:0>5}")
            os.makedirs(outpath, exist_ok=True)

            prompt = metadata["prompt"]
            batch_size = args.batch_size
            print(f"Prompt ({index: >3}/{len(metadatas)}): '{prompt}'")

            sample_path = os.path.join(outpath, "samples")
            os.makedirs(sample_path, exist_ok=True)
            with open(os.path.join(outpath, "metadata.jsonl"), "w") as fp:
                json.dump(metadata, fp)

            sample_count = 0
            n = args.n_samples
            for batch_idx in range((n + batch_size - 1) // batch_size):
                generator = torch.manual_seed(args.seed + index * 1000 + batch_idx)
                images = pipe(
                    prompt=prompt,
                    height=512,
                    width=512,
                    num_inference_steps=40,
                    guidance_scale=args.guidance_scale,
                    num_images_per_prompt=min(batch_size, n - sample_count),
                    generator=generator,
                ).images
                for image in images:
                    image.save(os.path.join(sample_path, f"{sample_count:05}.png"))
                    sample_count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_file", type=str)
    parser.add_argument("--base_model_path", type=str)
    parser.add_argument("--checkpoint_path", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    args = parser.parse_args()
    generate(args)
