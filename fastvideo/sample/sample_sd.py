# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from torch.utils.data import Dataset, DistributedSampler
from tqdm import tqdm


from fastvideo.utils.common import LORA_TARGET_MODULES as TARGET_MODULES


class PromptDataset(Dataset):
    def __init__(self, file_path: str) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            self.prompts = [line.strip() for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {"idx": idx, "prompt": self.prompts[idx]}


def setup_distributed() -> Tuple[int, int, int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ["WORLD_SIZE"])

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, True

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SD3 sampling.")

    return 0, 0, 1, False


def cleanup_distributed(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def get_dtype(mixed_precision: str) -> torch.dtype:
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def load_pipeline(
    args, device: torch.device, weight_dtype: torch.dtype
) -> StableDiffusion3Pipeline:
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        args.base_model_path, torch_dtype=weight_dtype
    )

    transformer_lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        init_lora_weights="gaussian",
        target_modules=TARGET_MODULES,
    )

    if args.lora_hf_path:
        pipeline.transformer = PeftModel.from_pretrained(
            pipeline.transformer, args.lora_hf_path
        )
        pipeline.transformer = pipeline.transformer.merge_and_unload()
    elif args.checkpoint_path:
        pipeline.transformer = get_peft_model(
            pipeline.transformer, transformer_lora_config
        )
        lora_path = os.path.join(args.checkpoint_path, "lora")
        if os.path.exists(lora_path):
            pipeline.transformer.load_adapter(
                lora_path, adapter_name="default", is_trainable=False
            )
        else:
            pipeline.transformer.load_state_dict(
                load_file(args.checkpoint_path), strict=True
            )

    pipeline.transformer.eval()
    pipeline.transformer.to(device, dtype=weight_dtype)
    pipeline.vae.to(device, dtype=weight_dtype)
    pipeline.text_encoder.to(device, dtype=weight_dtype)
    pipeline.text_encoder_2.to(device, dtype=weight_dtype)
    pipeline.text_encoder_3.to(device, dtype=weight_dtype)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def main(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rank, local_rank, world_size, is_distributed = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        for key, value in vars(args).items():
            print(f"{key}: {value}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = PromptDataset(args.prompts_file)
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
        if is_distributed
        else range(len(dataset))
    )

    weight_dtype = get_dtype(args.mixed_precision)
    pipeline = load_pipeline(args, device, weight_dtype)

    metadata_results: List[Dict[str, object]] = []
    indices = list(sampler)
    batch_size = args.batch_size

    for batch_start in tqdm(
        range(0, len(indices), batch_size),
        desc=f"[Rank {rank}] Sampling",
        total=(len(indices) + batch_size - 1) // batch_size,
        disable=rank > 0,
    ):
        batch_indices = indices[batch_start : batch_start + batch_size]
        batch_prompts = [dataset[i]["prompt"] for i in batch_indices]

        # Check if all images already exist
        all_exist = all(
            (output_dir / f"{idx:05d}.png").exists() for idx in batch_indices
        )

        if not all_exist:
            generators = [
                torch.Generator(device=device).manual_seed(
                    args.seed + idx + rank * 1000
                )
                for idx in batch_indices
            ]

            try:
                with torch.no_grad():
                    images = pipeline(
                        batch_prompts,
                        height=args.resolution,
                        width=args.resolution,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        generator=generators,
                    ).images

                for i, idx in enumerate(batch_indices):
                    save_path = output_dir / f"{idx:05d}.png"
                    images[i].save(save_path)
                del images
            except Exception as e:
                raise RuntimeError(
                    f"[Rank {rank}] Error processing batch starting at idx {batch_indices[0]}: {e}"
                ) from e

        for idx in batch_indices:
            prompt = dataset[idx]["prompt"]
            save_path = output_dir / f"{idx:05d}.png"
            metadata_results.append(
                {
                    "image": str(save_path),
                    "prompt": prompt,
                }
            )
        if rank == 0:
            print(
                f"[Rank {rank}] Generated batch of {len(batch_prompts)} images"
            )

    if is_distributed:
        all_metadata_results = [None] * world_size
        dist.all_gather_object(all_metadata_results, metadata_results)
        if rank == 0:
            merged_results = []
            for rank_metadata in all_metadata_results:
                if rank_metadata is not None:
                    merged_results.extend(rank_metadata)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(merged_results, f, indent=4, ensure_ascii=False)
    else:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metadata_results, f, indent=4, ensure_ascii=False)

    cleanup_distributed(is_distributed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample SD3 images from a txt prompt file."
    )
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="stabilityai/stable-diffusion-3.5-medium",
        help="Base SD3 model path.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="",
        help="Local LoRA checkpoint directory or safetensors checkpoint path.",
    )
    parser.add_argument(
        "--lora_hf_path",
        type=str,
        default="",
        help="Optional Hugging Face LoRA path. If set, it takes priority over checkpoint_path.",
    )
    parser.add_argument(
        "--prompts_file",
        type=str,
        required=True,
        help="Txt file containing one prompt per line.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save generated images.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        required=True,
        help="Path to save the output metadata JSON file.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Number of prompts to process in each batch.",
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=40, help="Number of inference steps."
    )
    parser.add_argument(
        "--guidance_scale", type=float, default=1.0, help="Guidance scale."
    )
    parser.add_argument(
        "--resolution", type=int, default=512, help="Output image resolution."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision for transformer/text encoders.",
    )
    parsed_args = parser.parse_args()
    main(parsed_args)
