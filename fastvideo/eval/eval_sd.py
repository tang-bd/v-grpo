# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]

import argparse
import json
import logging
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from fastvideo.rewards.aesthetic import AestheticRewardModel
from fastvideo.rewards.clip_score import CLIPScoreRewardModel
from fastvideo.rewards.geneval import GenEvalRewardModel
from fastvideo.rewards.hps_score import HPSClipRewardModel
from fastvideo.rewards.image_reward import ImageRewardModel
from fastvideo.rewards.ocr import OCRRewardModel
from fastvideo.rewards.open_clip_score import OpenCLIPScoreRewardModel
from fastvideo.rewards.pick_score import PickScoreRewardModel
from fastvideo.rewards.unified_reward import UnifiedRewardModel
from fastvideo.rewards.utils import compute_reward
from fastvideo.utils.common import LORA_TARGET_MODULES


logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)


def setup_distributed(rank: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "12355")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup_distributed() -> None:
    dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


class TextPromptDataset(Dataset):
    def __init__(self, dataset_path: str, split: str = "test") -> None:
        self.file_path = os.path.join(dataset_path, f"{split}.txt")
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Dataset file not found at {self.file_path}")
        with open(self.file_path, "r") as f:
            self.prompts = [line.strip() for line in f.readlines()]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int):
        return {"prompt": self.prompts[idx], "metadata": {}, "original_index": idx}


class GenevalPromptDataset(Dataset):
    def __init__(self, dataset_path: str, split: str = "test") -> None:
        self.file_path = os.path.join(dataset_path, f"{split}_metadata.jsonl")
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Dataset file not found at {self.file_path}")
        with open(self.file_path, "r", encoding="utf-8") as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item["prompt"] for item in self.metadatas]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int):
        return {
            "prompt": self.prompts[idx],
            "metadata": self.metadatas[idx],
            "original_index": idx,
        }


def collate_fn(examples):
    prompts = [example["prompt"] for example in examples]
    metadatas = [example["metadata"] for example in examples]
    indices = [example["original_index"] for example in examples]
    return prompts, metadatas, indices


def _tensor_batch_to_pil(images: torch.Tensor) -> List[Image.Image]:
    images = images.detach().float().cpu().clamp(0, 1)
    pil_images: List[Image.Image] = []
    for img in images:
        img_np = (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        pil_images.append(Image.fromarray(img_np))
    return pil_images


def build_scoring_fn(
    args,
    device: torch.device,
    all_reward_scorers: Dict[str, float],
    rank: int,
):
    """
    Build a scoring function equivalent to `flow_grpo.rewards.multi_score`
    but backed by reward models defined in this repository.
    """
    import concurrent.futures

    reward_models = []

    if "hpsv2" in all_reward_scorers:
        if args.hps_clip_path is None or args.hps_path is None:
            raise ValueError(
                "hps_clip_path and hps_path must be provided when using 'hpsv2' scorer."
            )
        reward_models.append(
            HPSClipRewardModel(
                device=str(device),
                clip_ckpt_path=args.hps_clip_path,
                hps_ckpt_path=args.hps_path,
            )
        )

    if "imagereward" in all_reward_scorers:
        reward_models.append(
            ImageRewardModel(
                model_name=args.image_reward_path,
                device=str(device),
                med_config=args.image_reward_med_config,
                http_proxy=args.image_reward_http_proxy,
                https_proxy=args.image_reward_https_proxy,
            )
        )

    if "aesthetic" in all_reward_scorers:
        reward_models.append(
            AestheticRewardModel(
                device=str(device),
                dtype=torch.float32,
                ckpt_path=args.aesthetic_ckpt_path,
            )
        )

    if "pickscore" in all_reward_scorers:
        reward_models.append(
            PickScoreRewardModel(
                device=str(device),
                http_proxy=args.pick_score_http_proxy,
                https_proxy=args.pick_score_https_proxy,
                norm_type=args.pick_score_norm_type,
            )
        )

    if "clipscore" in all_reward_scorers:
        if args.clip_score_type == "open_clip":
            reward_models.append(
                OpenCLIPScoreRewardModel(
                    clip_model_path=args.open_clip_score_path,
                    device=str(device),
                )
            )
        else:
            reward_models.append(CLIPScoreRewardModel(device=str(device)))

    if "unifiedreward" in all_reward_scorers:
        if args.unified_reward_url is None:
            raise ValueError(
                "unified_reward_url must be provided when using 'unifiedreward' scorer."
            )
        unified_reward_urls = args.unified_reward_url.split(",")
        num_urls = len(unified_reward_urls)
        ur_url_idx = rank % num_urls
        ur_url = unified_reward_urls[ur_url_idx]
        reward_models.append(
            UnifiedRewardModel(
                api_url=ur_url,
                default_question_type=args.unified_reward_default_question_type,
                num_workers=args.unified_reward_num_workers,
            )
        )

    if "geneval" in all_reward_scorers:
        if args.geneval_url is None:
            raise ValueError(
                "geneval_url must be provided when using 'geneval' scorer."
            )
        reward_models.append(GenEvalRewardModel(url=args.geneval_url))

    if "ocr" in all_reward_scorers:
        reward_models.append(OCRRewardModel())

    if not reward_models:
        raise ValueError(
            f"No reward models configured for scorers: {list(all_reward_scorers.keys())}"
        )

    model_name_to_key = {
        "HPSClipRewardModel": "hpsv2",
        "ImageRewardModel": "imagereward",
        "AestheticRewardModel": "aesthetic",
        "PickScoreRewardModel": "pickscore",
        "UnifiedRewardModel": "unifiedreward",
        "CLIPScoreRewardModel": "clipscore",
        "OpenCLIPScoreRewardModel": "clipscore",
        "GenEvalRewardModel": "geneval",
        "OCRRewardModel": "ocr",
    }

    def scoring_fn(
        images: torch.Tensor,
        prompts: List[str],
        metadata: List[dict],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(reward_models))
        pil_images = _tensor_batch_to_pil(images)

        future_dict = compute_reward(
            executor, pil_images, prompts, metadata, reward_models
        )

        all_scores: Dict[str, torch.Tensor] = {}
        all_successes: Dict[str, torch.Tensor] = {}

        for future in concurrent.futures.as_completed(future_dict):
            reward_model = future_dict[future]
            model_name = type(reward_model).__name__
            key = model_name_to_key.get(model_name, model_name)

            rewards, successes = future.result()
            rewards_tensor = torch.tensor(
                rewards, dtype=torch.float32, device=images.device
            )
            successes_tensor = torch.tensor(
                successes, dtype=torch.int32, device=images.device
            )

            all_scores[key] = rewards_tensor
            all_successes[key] = successes_tensor

        return all_scores, all_successes

    return scoring_fn


def main(args):
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    setup_distributed(rank, world_size)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    seed = args.seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    mixed_precision_dtype = None
    if args.mixed_precision == "fp16":
        mixed_precision_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        mixed_precision_dtype = torch.bfloat16
    enable_amp = mixed_precision_dtype is not None

    if is_main_process(rank):
        print(f"Running distributed evaluation with {world_size} GPUs.")
        if enable_amp:
            print(f"Using mixed precision: {args.mixed_precision}")
        os.makedirs(args.output_dir, exist_ok=True)
        if args.save_images:
            os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)

    results_filepath = os.path.join(args.output_dir, "evaluation_results.jsonl")

    if is_main_process(rank):
        print("Loading model and pipeline...")

    if args.model_type == "sd3":
        pipeline = StableDiffusion3Pipeline.from_pretrained(args.base_model_path)
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=LORA_TARGET_MODULES,
        )
    else:
        raise ValueError(f"Unsupported model type: {args.model_type}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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
            pipeline.transformer.load_state_dict(load_file(args.checkpoint_path))

    pipeline.transformer.eval()
    text_encoder_dtype = mixed_precision_dtype if enable_amp else torch.float32

    pipeline.transformer.to(device, dtype=text_encoder_dtype)
    pipeline.vae.to(device, dtype=torch.float32)
    pipeline.text_encoder.to(device, dtype=text_encoder_dtype)
    pipeline.text_encoder_2.to(device, dtype=text_encoder_dtype)
    pipeline.text_encoder_3.to(device, dtype=text_encoder_dtype)

    pipeline.set_progress_bar_config(
        position=1,
        disable=not is_main_process(rank),
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    dataset_path = f"{args.dataset_path}/{args.dataset}"
    if is_main_process(rank):
        print(f"Loading dataset from: {dataset_path}")

    if args.dataset == "geneval":
        dataset = GenevalPromptDataset(dataset_path, split="test")
        all_reward_scorers = {"geneval": 1.0}
        eval_batch_size = 16
    elif args.dataset == "ocr":
        dataset = TextPromptDataset(dataset_path, split="test")
        all_reward_scorers = {"ocr": 1.0}
        eval_batch_size = 16
    elif args.dataset == "pickscore":
        dataset = TextPromptDataset(dataset_path, split="test")
        all_reward_scorers = {
            "imagereward": 1.0,
            "pickscore": 1.0,
            "aesthetic": 1.0,
            "unifiedreward": 1.0,
            "clipscore": 1.0,
            "hpsv2": 1.0,
        }
        eval_batch_size = 16
    elif args.dataset == "drawbench":
        dataset = TextPromptDataset(dataset_path, split="test")
        all_reward_scorers = {
            "imagereward": 1.0,
            "pickscore": 1.0,
            "aesthetic": 1.0,
            "unifiedreward": 1.0,
            "clipscore": 1.0,
            "hpsv2": 1.0,
        }
        eval_batch_size = 16
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=False
    )
    dataloader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        shuffle=False,
    )

    if is_main_process(rank):
        print("Initializing reward models...")
    scoring_fn = build_scoring_fn(args, device, all_reward_scorers, rank)

    generator = torch.Generator(device=device).manual_seed(seed)

    results_this_rank = []

    for batch in tqdm(
        dataloader, desc=f"Evaluating (Rank {rank})", disable=not is_main_process(rank)
    ):
        prompts, metadata, indices = batch
        current_batch_size = len(prompts)

        with torch.cuda.amp.autocast(enabled=enable_amp, dtype=mixed_precision_dtype):
            with torch.no_grad():
                images = pipeline(
                    prompts,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    output_type="pt",
                    height=args.resolution,
                    width=args.resolution,
                    generator=generator,
                )[0]

        all_scores, _ = scoring_fn(images, prompts, metadata)

        for i in range(current_batch_size):
            sample_idx = indices[i]
            result_item = {
                "sample_id": sample_idx,
                "prompt": prompts[i],
                "metadata": metadata[i] if metadata else {},
                "scores": {},
            }

            if args.save_images:
                image_path = os.path.join(
                    args.output_dir, "images", f"{sample_idx:05d}.jpg"
                )
                pil_image = Image.fromarray(
                    (images[i].float().cpu().numpy().transpose(1, 2, 0) * 255).astype(
                        np.uint8
                    )
                )
                pil_image.save(image_path)
                result_item["image_path"] = image_path

            for score_name, score_values in all_scores.items():
                if isinstance(score_values, torch.Tensor):
                    result_item["scores"][score_name] = (
                        score_values[i].detach().cpu().item()
                    )
                else:
                    result_item["scores"][score_name] = float(score_values[i])

            results_this_rank.append(result_item)

        del images, all_scores
        torch.cuda.empty_cache()

    dist.barrier()

    all_gathered_results = [None] * world_size
    dist.all_gather_object(all_gathered_results, results_this_rank)

    if is_main_process(rank):
        flat_results = [item for sublist in all_gathered_results for item in sublist]
        flat_results.sort(key=lambda x: x["sample_id"])

        with open(results_filepath, "w") as f_out:
            for result_item in flat_results:
                f_out.write(json.dumps(result_item) + "\n")

        print(
            f"\nEvaluation finished. All {len(flat_results)} results saved to {results_filepath}"
        )

        all_scores_agg = defaultdict(list)
        for result in flat_results:
            for score_name, score_value in result["scores"].items():
                if isinstance(score_value, (int, float)):
                    all_scores_agg[score_name].append(score_value)

        average_scores = {
            name: np.mean(list(filter(lambda score: score != -10.0, scores)))
            for name, scores in all_scores_agg.items()
        }

        print("\n--- Average Scores ---")
        if not average_scores:
            print("No scores were found to average.")
        else:
            for name, avg_score in sorted(average_scores.items()):
                print(f"{name:<20}: {avg_score:.4f}")
        print("----------------------")

        avg_scores_filepath = os.path.join(args.output_dir, "average_scores.json")
        with open(avg_scores_filepath, "w") as f_avg:
            json.dump(average_scores, f_avg, indent=4)
        print(f"Average scores also saved to {avg_scores_filepath}")

    cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SD3 diffusion model in a distributed manner."
    )
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="stabilityai/stable-diffusion-3.5-medium",
        help="Path to the base model.",
    )
    parser.add_argument(
        "--lora_hf_path",
        type=str,
        default="",
        help="Huggingface path for LoRA.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="",
        help="Local path to the LoRA checkpoint directory.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["sd3"],
        help="Type of the base model.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["geneval", "ocr", "pickscore", "drawbench"],
        help="Dataset type.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="dataset",
        help="Path to the dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_output",
        help="Directory to save evaluation results and generated images.",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=40,
        help="Number of inference steps for the diffusion pipeline.",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Resolution of the generated images.",
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        help="Include this flag to save generated images to the output directory.",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="no",
        choices=["no", "fp16", "bf16"],
        help="Whether to use mixed precision.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for deterministic evaluation (per-rank seed = seed + rank).",
    )

    parser.add_argument(
        "--hps_clip_path",
        type=str,
        default=None,
        help="Path to the HPS clip model checkpoint.",
    )
    parser.add_argument(
        "--hps_path",
        type=str,
        default=None,
        help="Path to the HPS model checkpoint.",
    )
    parser.add_argument(
        "--image_reward_path",
        type=str,
        default="ImageReward-v1.0",
        help="Name or path of the ImageReward model (default matches DiffusionNFT setup).",
    )
    parser.add_argument(
        "--image_reward_med_config",
        type=str,
        default=None,
        help="Path to the ImageReward config",
    )
    parser.add_argument(
        "--image_reward_http_proxy",
        type=str,
        default=None,
        help="HTTP proxy for ImageReward",
    )
    parser.add_argument(
        "--image_reward_https_proxy",
        type=str,
        default=None,
        help="HTTPS proxy for ImageReward",
    )
    parser.add_argument(
        "--open_clip_score_path",
        type=str,
        default=None,
        help="Path to the OpenCLIP score model (if using open_clip for clipscore)",
    )
    parser.add_argument(
        "--pick_score_http_proxy",
        type=str,
        default=None,
        help="HTTP proxy for PickScore",
    )
    parser.add_argument(
        "--pick_score_https_proxy",
        type=str,
        default=None,
        help="HTTPS proxy for PickScore",
    )
    parser.add_argument(
        "--pick_score_norm_type",
        type=str,
        default="diffusionnft",
        choices=["diffusionnft", "mixgrpo"],
        help="Normalization type for PickScoreRewardModel",
    )
    parser.add_argument(
        "--unified_reward_url",
        type=str,
        default="http://127.0.0.1:17140",
        help="Comma-separated URLs for UnifiedReward service (default matches DiffusionNFT unifiedreward_scorer).",
    )
    parser.add_argument(
        "--unified_reward_default_question_type",
        type=str,
        default="score",
        help="Default question type for UnifiedReward model",
    )
    parser.add_argument(
        "--unified_reward_num_workers",
        type=int,
        default=8,
        help="Number of workers for UnifiedReward model",
    )
    parser.add_argument(
        "--clip_score_type",
        type=str,
        default="clip",
        choices=["clip", "open_clip"],
        help="Implementation backend for clipscore",
    )
    parser.add_argument(
        "--geneval_url",
        type=str,
        default=None,
        help="URL endpoint for GenEvalRewardModel",
    )
    parser.add_argument(
        "--aesthetic_ckpt_path",
        type=str,
        default=None,
        help="Path to the aesthetic MLP checkpoint.",
    )

    parsed_args = parser.parse_args()
    main(parsed_args)
