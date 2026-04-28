# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]
#
# This file has been modified by [ByteDance Ltd. and/or its affiliates.] in 2025.
#
# Original file was released under [Apache License 2.0], with the full license text
# available at [https://github.com/hao-ai-lab/FastVideo/blob/main/LICENSE].
#
# This modified file is released under the same license.

import argparse
import concurrent.futures
import json
import os
import time
from collections import deque

import torch
import torch.distributed as dist
import wandb
import wandb.util
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, FluxTransformer2DModel
from diffusers.image_processor import VaeImageProcessor
from diffusers.optimization import get_scheduler
from diffusers.utils.torch_utils import randn_tensor
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from fastvideo.data.latent_flux_rl_datasets import (
    LatentDataset,
    latent_collate_function,
)
from fastvideo.rewards.geneval import GenEvalRewardModel
from fastvideo.rewards.hps_score import HPSClipRewardModel
from fastvideo.rewards.image_reward import ImageRewardModel
from fastvideo.rewards.ocr import OCRRewardModel
from fastvideo.rewards.open_clip_score import OpenCLIPScoreRewardModel
from fastvideo.rewards.pick_score import PickScoreRewardModel
from fastvideo.rewards.unified_reward import UnifiedRewardModel
from fastvideo.rewards.utils import compute_reward
from fastvideo.utils.common import (
    LORA_TARGET_MODULES,
    assert_eq,
    gather_tensor,
    main_print,
    save_checkpoint,
    sd3_time_shift,
)
from fastvideo.utils.dpm_solver import DPMState, dpm_step, flow_grpo_step
from fastvideo.utils.fsdp_util import apply_fsdp_checkpointing, get_dit_fsdp_kwargs


def run_sample_step(
    args,
    z,
    progress_bar,
    sigma_schedule,
    transformer,
    encoder_hidden_states,
    pooled_prompt_embeds,
    text_ids,
    image_ids,
):
    if "dpmsolver" in args.dpm_algorithm_type:
        dpm_state = DPMState(order=args.dpm_solver_order)

    for i in progress_bar:
        sigma = sigma_schedule[i]
        timestep_value = int(sigma * 1000)
        timesteps = torch.full(
            [encoder_hidden_states.shape[0]],
            timestep_value,
            device=z.device,
            dtype=torch.long,
        )
        transformer.eval()
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=z,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timesteps / 1000,
                guidance=torch.tensor([3.5], device=z.device, dtype=torch.bfloat16),
                txt_ids=text_ids.repeat(encoder_hidden_states.shape[1], 1),
                pooled_projections=pooled_prompt_embeds,
                img_ids=image_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
        if args.dpm_algorithm_type == "null":
            z = flow_grpo_step(
                model_output=pred,
                latents=z.to(torch.float32),
                sigmas=sigma_schedule,
                index=i,
            )
        elif "dpmsolver" in args.dpm_algorithm_type:
            z = dpm_step(
                args,
                model_output=pred,
                sample=z.to(torch.float32),
                step_index=i,
                timesteps=sigma_schedule[:-1],
                dpm_state=dpm_state,
                generator=torch.Generator(device=z.device),
                sde_solver=False,
                sigmas=sigma_schedule,
            )
        z = z.to(torch.bfloat16)

    return z


def prepare_latent_image_ids(height, width, device, dtype):
    latent_image_ids = torch.zeros(height, width, 3)
    latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
    latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

    latent_image_id_height, latent_image_id_width, latent_image_id_channels = (
        latent_image_ids.shape
    )

    latent_image_ids = latent_image_ids.reshape(
        latent_image_id_height * latent_image_id_width, latent_image_id_channels
    )

    return latent_image_ids.to(device=device, dtype=dtype)


def pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(
        batch_size, num_channels_latents, height // 2, 2, width // 2, 2
    )
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(
        batch_size, (height // 2) * (width // 2), num_channels_latents * 4
    )

    return latents


def unpack_latents(latents, height, width, vae_scale_factor):
    batch_size, _, channels = latents.shape

    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents


def calc_surrogate(
    args,
    transformer,
    encoder_hidden_states,
    pooled_prompt_embeds,
    text_ids,
    image_ids,
    latents,
    noise,
    sigmas,
):
    while sigmas.ndim < latents.ndim:
        sigmas = sigmas.unsqueeze(-1)

    noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

    model_pred = transformer(
        hidden_states=noisy_latents,
        encoder_hidden_states=encoder_hidden_states,
        timestep=((sigmas * 1000).to(torch.long) / 1000).to(torch.float32).view(-1),
        guidance=torch.tensor([3.5], device=noisy_latents.device, dtype=torch.bfloat16),
        txt_ids=text_ids.repeat(encoder_hidden_states.shape[1], 1),
        pooled_projections=pooled_prompt_embeds,
        img_ids=image_ids,
        joint_attention_kwargs=None,
        return_dict=False,
    )[0]

    if args.eps_pred:
        x0_pred = noisy_latents - sigmas * model_pred
        x1_pred = x0_pred + model_pred
        pred = x1_pred
        surrogate = -torch.mean(
            ((x1_pred.float() - noise.float()) ** 2).reshape(noise.shape[0], -1), dim=1
        )
        if args.self_normalize:
            surrogate = surrogate / torch.mean(
                torch.abs(
                    (x1_pred.detach().float() - noise.float()).reshape(
                        noise.shape[0], -1
                    )
                ),
                dim=1,
            )
    elif args.x0_pred:
        x0_pred = noisy_latents - sigmas * model_pred
        pred = x0_pred
        surrogate = -torch.mean(
            ((x0_pred.float() - latents.float()) ** 2).reshape(noise.shape[0], -1),
            dim=1,
        )
        if args.self_normalize:
            surrogate = surrogate / torch.mean(
                torch.abs(
                    (x0_pred.detach().float() - latents.float()).reshape(
                        noise.shape[0], -1
                    )
                ),
                dim=1,
            )
    else:
        target = noise - latents
        pred = model_pred
        surrogate = -torch.mean(
            ((model_pred.float() - target.float()) ** 2).reshape(noise.shape[0], -1),
            dim=1,
        )
        if args.self_normalize:
            surrogate = surrogate / torch.mean(
                torch.abs(
                    (model_pred.detach().float() - target.float()).reshape(
                        noise.shape[0], -1
                    )
                ),
                dim=1,
            )

    return pred if args.kl_coeff > 0 else None, surrogate.view(-1)


def sample_reference_model(
    args,
    device,
    transformer,
    vae,
    encoder_hidden_states,
    pooled_prompt_embeds,
    text_ids,
    reward_models,
    caption,
    metadata,
    global_step,
    reward_weights,
):
    w, h = args.w, args.h
    sample_steps = args.sampling_steps
    sigma_schedule = torch.linspace(1, 0, args.sampling_steps + 1).to(device)

    sigma_schedule = sd3_time_shift(args.shift, sigma_schedule)

    assert_eq(
        len(sigma_schedule),
        sample_steps + 1,
        "sigma_schedule must have length sample_steps + 1",
    )

    B = encoder_hidden_states.shape[0]
    SPATIAL_DOWNSAMPLE = 8
    IN_CHANNELS = 16
    latent_w, latent_h = w // SPATIAL_DOWNSAMPLE, h // SPATIAL_DOWNSAMPLE

    batch_size = args.rollout_batch_size
    batch_indices = torch.chunk(torch.arange(B), B // batch_size)

    minibatch_size = args.optim_batch_size * args.gradient_accumulation_steps
    num_minibatches = B // minibatch_size

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(reward_models))

    all_latents = []
    all_sigmas = []
    all_noise = []
    all_log_probs = []
    all_preds = []
    all_futures = []
    all_image_ids = []
    train_timesteps = args.grpo_samples
    sigmas = torch.linspace(1, 1 / args.optim_steps, args.optim_steps).to(device)
    sigmas = sd3_time_shift(args.shift, sigmas)
    if dist.get_rank() == 0:
        sampling_time = 0
    if args.grpo_init_same == "batch":
        if args.stratified_sampling:
            minibatch_sigmas = (
                torch.cat(
                    [
                        chunk[torch.randint(len(chunk), (1,))]
                        for chunk in torch.tensor_split(sigmas, train_timesteps)
                    ],
                    dim=0,
                )
                .unsqueeze(0)
                .repeat(batch_size, 1)
            )
        else:
            perms = torch.randperm(sigmas.shape[0]).to(device)
            minibatch_sigmas = (
                sigmas.to(device)[perms][:train_timesteps]
                .unsqueeze(0)
                .repeat(batch_size, 1)
            )
        minibatch_noise = (
            randn_tensor(
                (
                    1,
                    train_timesteps,
                    (latent_h // 2) * (latent_w // 2),
                    IN_CHANNELS * 4,
                ),
                dtype=torch.float32,
            )
            .repeat(batch_size, 1, 1, 1)
            .to(device)
        )
        dist.broadcast(minibatch_sigmas, src=0)
        dist.broadcast(minibatch_noise, src=0)
    for index, batch_idx in enumerate(batch_indices):
        if dist.get_rank() == 0:
            meta_sampling_time = time.time()
        batch_encoder_hidden_states = encoder_hidden_states[batch_idx]
        batch_pooled_prompt_embeds = pooled_prompt_embeds[batch_idx]
        batch_text_ids = text_ids[0]
        batch_caption = [caption[i] for i in batch_idx]
        batch_metadata = [metadata[i] for i in batch_idx]
        input_latents = torch.randn(
            (len(batch_idx), IN_CHANNELS, latent_h, latent_w),
            device=device,
            dtype=torch.float32,
        )
        input_latents_new = pack_latents(
            input_latents, len(batch_idx), IN_CHANNELS, latent_h, latent_w
        )
        image_ids = prepare_latent_image_ids(
            latent_h // 2, latent_w // 2, device, torch.bfloat16
        )
        progress_bar = tqdm(
            range(0, sample_steps),
            desc="Sampling Progress",
            disable=not dist.is_initialized() or dist.get_rank() != 0,
        )
        with torch.no_grad():
            latents = run_sample_step(
                args,
                input_latents_new,
                progress_bar,
                sigma_schedule,
                transformer,
                batch_encoder_hidden_states,
                batch_pooled_prompt_embeds,
                batch_text_ids,
                image_ids,
            )
        if dist.get_rank() == 0:
            sampling_time += time.time() - meta_sampling_time
            main_print(
                f"##### Sampling time per data: {sampling_time / (index + 1)} seconds"
            )

        if args.grpo_init_same != "batch":
            if args.grpo_init_same == "minibatch":
                init_group_size = minibatch_size
            elif args.grpo_init_same == "group":
                init_group_size = args.num_generations
            elif args.grpo_init_same == "none":
                init_group_size = 1
            assert args.rollout_batch_size % init_group_size == 0, (
                f"rollout_batch_size {args.rollout_batch_size} must be divisible by init_group_size {init_group_size}"
            )

            if args.stratified_sampling:
                minibatch_sigmas = torch.cat(
                    [
                        chunk[
                            torch.randint(
                                len(chunk), (latents.shape[0] // init_group_size, 1)
                            )
                        ]
                        for chunk in torch.tensor_split(sigmas, train_timesteps)
                    ],
                    dim=1,
                ).repeat_interleave(init_group_size, dim=0)
            else:
                perms = torch.stack(
                    [
                        torch.randperm(sigmas.shape[0])
                        for _ in range(latents.shape[0] // init_group_size)
                    ]
                ).to(latents.device)
                minibatch_sigmas = (
                    sigmas.unsqueeze(0)
                    .repeat(latents.shape[0] // init_group_size, 1)
                    .to(latents.device)[
                        torch.arange(latents.shape[0] // init_group_size).to(
                            latents.device
                        )[:, None],
                        perms,
                    ][:, :train_timesteps]
                    .repeat_interleave(init_group_size, dim=0)
                )
            minibatch_noise = (
                randn_tensor(
                    (
                        latents.shape[0] // init_group_size,
                        train_timesteps,
                        *latents.shape[1:],
                    ),
                    dtype=latents.dtype,
                )
                .to(latents.device)
                .repeat_interleave(init_group_size, dim=0)
            )

            if args.grpo_init_same == "minibatch":
                dist.broadcast(minibatch_sigmas, src=0)
                dist.broadcast(minibatch_noise, src=0)

        all_sigmas.append(minibatch_sigmas)
        if args.kl_coeff > 0:
            minibatch_preds = torch.zeros(
                latents.shape[0],
                train_timesteps,
                latents.shape[1],
                latents.shape[2],
                device=latents.device,
            )
        minibatch_surrogates = torch.zeros(
            latents.shape[0], train_timesteps, device=latents.device
        )
        if num_minibatches > 1:
            with torch.no_grad():
                for j in tqdm(
                    range(0, train_timesteps),
                    desc="Calculating surrogates",
                    disable=not dist.is_initialized() or dist.get_rank() != 0,
                ):
                    preds, minibatch_surrogates[:, j] = calc_surrogate(
                        args,
                        transformer,
                        batch_encoder_hidden_states,
                        batch_pooled_prompt_embeds,
                        batch_text_ids,
                        image_ids,
                        latents,
                        minibatch_noise[:, j],
                        minibatch_sigmas[:, j],
                    )
                    if args.kl_coeff > 0:
                        minibatch_preds[:, j] = preds
        all_noise.append(minibatch_noise)
        all_log_probs.append(minibatch_surrogates)
        if args.kl_coeff > 0:
            all_preds.append(minibatch_preds)
        all_image_ids.append(image_ids.unsqueeze(0).repeat(batch_size, 1, 1))
        all_latents.append(latents)
        vae.enable_tiling()

        image_processor = VaeImageProcessor(16)
        rank = int(os.environ["RANK"])
        decoded_images = []

        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(len(latents) // args.decode_batch_size):
                    unpacked_latents = unpack_latents(
                        latents[
                            i * args.decode_batch_size : (i + 1)
                            * args.decode_batch_size
                        ],
                        h,
                        w,
                        8,
                    )
                    unpacked_latents = (unpacked_latents / 0.3611) + 0.1159
                    images = vae.decode(unpacked_latents, return_dict=False)[0]
                    decoded_images.extend(image_processor.postprocess(images))
        image_dir = f"{args.output_dir}/{args.experiment_name}/images"
        os.makedirs(image_dir, exist_ok=True)
        if index == 0:
            for i in range(len(decoded_images)):
                decoded_images[i].save(f"{image_dir}/flux_{global_step}_{rank}_{i}.png")

        futures = compute_reward(
            executor,
            decoded_images,
            batch_caption,
            batch_metadata,
            reward_models,
        )
        all_futures.append(futures)

    all_latents = torch.cat(all_latents, dim=0)
    all_log_probs = torch.cat(all_log_probs, dim=0)
    all_sigmas = torch.cat(all_sigmas, dim=0)
    all_noise = torch.cat(all_noise, dim=0)
    if args.kl_coeff > 0:
        all_preds = torch.cat(all_preds, dim=0)
    all_image_ids = torch.cat(all_image_ids, dim=0)

    all_multi_rewards = {}
    all_multi_successes = {}
    for future_dict in all_futures:
        for future in concurrent.futures.as_completed(future_dict):
            try:
                reward_model = future_dict[future]
                model_name = type(reward_model).__name__
                rewards, successes = future.result()
                if model_name not in all_multi_rewards:
                    all_multi_rewards[model_name] = []
                    all_multi_successes[model_name] = []
                all_multi_rewards[model_name].append(
                    torch.tensor(rewards, device=device, dtype=torch.float32)
                )
                all_multi_successes[model_name].append(
                    torch.tensor(successes, device=device, dtype=torch.long)
                )
            except Exception as e:
                print(f"Error computing reward with {model_name}: {e}")
                all_multi_rewards[model_name].append(
                    torch.tensor(
                        [0.0] * args.rollout_batch_size,
                        device=device,
                        dtype=torch.float32,
                    )
                )
                all_multi_successes[model_name].append(
                    torch.tensor(
                        [0] * args.rollout_batch_size, device=device, dtype=torch.long
                    )
                )
    all_multi_rewards = {
        model_name: torch.cat(rewards, dim=0)
        for model_name, rewards in all_multi_rewards.items()
    }
    all_multi_successes = {
        model_name: torch.cat(successes, dim=0)
        for model_name, successes in all_multi_successes.items()
    }

    all_rewards = torch.zeros(all_latents.shape[0], device=device, dtype=torch.float32)
    all_successes = torch.zeros(all_latents.shape[0], device=device, dtype=torch.long)

    for i in range(all_rewards.shape[0]):
        all_success = True
        for model_name in all_multi_rewards.keys():
            if all_multi_successes[model_name][i] != 1:
                all_success = False
                break

        if all_success:
            for model_name in all_multi_rewards.keys():
                all_rewards[i] += (
                    all_multi_rewards[model_name][i] * reward_weights[model_name]
                )
                all_successes[i] = 1

    n_success = (all_successes == 1).sum()
    if n_success > 0:
        all_rewards[all_successes == 0] = (
            all_rewards[all_successes == 1].sum() / n_success
        )

    return (
        all_rewards,
        all_multi_rewards,
        all_latents,
        all_log_probs,
        all_sigmas,
        all_noise,
        all_preds,
        all_image_ids,
        sigmas,
    )


def train_one_step(
    args,
    device,
    transformer,
    vae,
    reward_models,
    optimizer,
    lr_scheduler,
    loader,
    max_grad_norm,
    global_step,
    reward_weights,
):
    total_loss = 0.0
    kl_total_loss = 0.0
    policy_total_loss = 0.0
    total_clip_frac = 0.0
    total_ratio = 0.0
    total_avg_surrogate = 0.0
    optimizer.zero_grad()
    (
        encoder_hidden_states,
        pooled_prompt_embeds,
        text_ids,
        caption,
        metadata,
    ) = next(loader)

    def repeat_tensor(tensor):
        if tensor is None:
            return None
        return torch.repeat_interleave(tensor, args.num_generations, dim=0)

    encoder_hidden_states = repeat_tensor(encoder_hidden_states)
    pooled_prompt_embeds = repeat_tensor(pooled_prompt_embeds)
    text_ids = repeat_tensor(text_ids)

    if isinstance(caption, str):
        caption = [caption] * args.num_generations
    elif isinstance(caption, list):
        caption = [item for item in caption for _ in range(args.num_generations)]
    else:
        raise ValueError(f"Unsupported caption type: {type(caption)}")
    metadata = [item for item in metadata for _ in range(args.num_generations)]

    (
        reward,
        multi_reward,
        all_latents,
        all_log_probs,
        all_sigmas,
        all_noise,
        all_preds,
        all_image_ids,
        sigmas,
    ) = sample_reference_model(
        args,
        device,
        transformer,
        vae,
        encoder_hidden_states,
        pooled_prompt_embeds,
        text_ids,
        reward_models,
        caption,
        metadata,
        global_step,
        reward_weights,
    )

    torch.cuda.empty_cache()

    batch_size = args.train_batch_size * args.num_generations
    device = all_latents.device

    minibatch_size = args.optim_batch_size * args.gradient_accumulation_steps
    num_minibatches = batch_size // minibatch_size

    samples = {
        "latents": all_latents,
        "log_probs": all_log_probs,
        "sigmas": all_sigmas,
        "noise": all_noise,
        "image_ids": all_image_ids,
        "text_ids": text_ids,
        "encoder_hidden_states": encoder_hidden_states,
        "pooled_prompt_embeds": pooled_prompt_embeds,
    }
    if args.kl_coeff > 0:
        samples["preds"] = all_preds

    samples["rewards"] = {}
    gathered_multi_reward = {}
    for model_name, model_rewards in sorted(multi_reward.items()):
        gathered_multi_reward[model_name] = gather_tensor(
            model_rewards.to(torch.float32)
        )
        if args.multi_reward_mix == "advantage_aggr":
            samples["rewards"][model_name] = model_rewards.to(torch.float32)
    gathered_reward = gather_tensor(reward.to(torch.float32))
    if args.multi_reward_mix == "reward_aggr":
        samples["rewards"] = reward.to(torch.float32)

    if dist.get_rank() == 0:
        print(
            f"{args.reward_model}",
            {
                model_name: model_rewards
                for model_name, model_rewards in gathered_multi_reward.items()
            },
        )
        print(
            f"mean_{args.reward_model}",
            {
                model_name: model_rewards.mean().item()
                for model_name, model_rewards in gathered_multi_reward.items()
            },
        )
        print(
            f"std_{args.reward_model}",
            {
                model_name: model_rewards.std().item()
                for model_name, model_rewards in gathered_multi_reward.items()
            },
        )
        print(f"mean_{args.reward_model}", gathered_reward.mean().item())
        print(f"std_{args.reward_model}", gathered_reward.std().item())
        reward_dir = f"{args.output_dir}/{args.experiment_name}"
        with open(
            f"{reward_dir}/flux_{args.reward_model}_{args.experiment_name}.txt", "a"
        ) as f:
            if args.multi_reward_mix == "advantage_aggr":
                for model_name, model_rewards in gathered_multi_reward.items():
                    f.write(f"{model_name}: {model_rewards.mean().item()}\n")
            elif args.multi_reward_mix == "reward_aggr":
                f.write(f"reward: {gathered_reward.mean().item()}\n")

    if args.multi_reward_mix == "advantage_aggr":
        model_advantages = {}
        for model_name, model_rewards in samples["rewards"].items():
            n = len(model_rewards) // (args.num_generations)
            advantages = torch.zeros_like(model_rewards)

            for i in range(n):
                start_idx = i * args.num_generations
                end_idx = (i + 1) * args.num_generations
                group_rewards = model_rewards[start_idx:end_idx]
                if args.advantage_mean == "batch":
                    mean = gathered_multi_reward[model_name].mean()
                elif args.advantage_mean == "group":
                    mean = group_rewards.mean()
                else:
                    mean = 0.0
                if args.advantage_std == "batch":
                    std = gathered_multi_reward[model_name].std() + 1e-8
                elif args.advantage_std == "group":
                    std = group_rewards.std() + 1e-8
                else:
                    std = 1.0
                advantages[start_idx:end_idx] += (group_rewards - mean) / std

            model_advantages[model_name] = advantages
        merged_advantages = torch.zeros_like(
            samples["rewards"][list(samples["rewards"].keys())[0]]
        )
        for model_name, model_advs in model_advantages.items():
            merged_advantages += model_advs * reward_weights[model_name]
        samples["advantages"] = merged_advantages

    elif args.multi_reward_mix == "reward_aggr":
        n = len(samples["rewards"]) // (args.num_generations)
        advantages = torch.zeros_like(samples["rewards"])

        for i in range(n):
            start_idx = i * args.num_generations
            end_idx = (i + 1) * args.num_generations
            group_rewards = samples["rewards"][start_idx:end_idx]
            if args.advantage_mean == "batch":
                mean = gathered_reward.mean()
            elif args.advantage_mean == "group":
                mean = group_rewards.mean()
            else:
                mean = 0.0
            if args.advantage_std == "batch":
                std = gathered_reward.std() + 1e-8
            elif args.advantage_std == "group":
                std = group_rewards.std() + 1e-8
            else:
                std = 1.0
            advantages[start_idx:end_idx] = (group_rewards - mean) / std

        samples["advantages"] = advantages
    else:
        raise ValueError(f"multi_reward_mix {args.multi_reward_mix} is not supported.")

    samples_batched = {
        k: v.view(
            batch_size // args.optim_batch_size, args.optim_batch_size, *v.shape[1:]
        )
        for k, v in samples.items()
        if k != "rewards"
    }
    samples_batched_list = [
        dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
    ]
    train_timesteps = args.grpo_samples
    if dist.get_rank() == 0:
        optimize_sampling_time = 0

    for i, sample in list(enumerate(samples_batched_list)):
        if dist.get_rank() == 0:
            meta_optimize_sampling_time = time.time()
        clip_range = args.clip_range

        lower_adv_clip_max = (
            args.lower_adv_clip_max
            if args.lower_adv_clip_max is not None
            else args.adv_clip_max
        )
        upper_adv_clip_max = (
            args.upper_adv_clip_max
            if args.upper_adv_clip_max is not None
            else args.adv_clip_max
        )

        pred, new_surrogates = calc_surrogate(
            args,
            transformer,
            sample["encoder_hidden_states"].repeat_interleave(train_timesteps, dim=0),
            sample["pooled_prompt_embeds"].repeat_interleave(train_timesteps, dim=0),
            sample["text_ids"][0],
            sample["image_ids"][0],
            sample["latents"].repeat_interleave(train_timesteps, dim=0),
            sample["noise"].flatten(0, 1),
            sample["sigmas"].flatten(0, 1),
        )
        new_surrogates = new_surrogates.view(*sample["log_probs"].shape)
        if args.kl_coeff > 0:
            pred = pred.view(*sample["preds"].shape)
            kl_loss = (
                torch.mean((pred.float() - sample["preds"].detach().float()) ** 2)
                / args.gradient_accumulation_steps
            )
        else:
            kl_loss = torch.tensor(
                0.0, device=new_surrogates.device, dtype=new_surrogates.dtype
            )

        old_surrogates = (
            sample["log_probs"] if num_minibatches > 1 else new_surrogates.detach()
        )

        ratio = torch.exp(new_surrogates.mean(dim=1) - old_surrogates.mean(dim=1))

        if args.adv_soft_clip:
            advantages = sample["advantages"].clone()
            advantages[advantages < 0] = (
                advantages[advantages < 0] / lower_adv_clip_max
            ).tanh() * lower_adv_clip_max
            advantages[advantages > 0] = (
                advantages[advantages > 0] / upper_adv_clip_max
            ).tanh() * upper_adv_clip_max
        else:
            advantages = torch.clamp(
                sample["advantages"],
                -lower_adv_clip_max,
                upper_adv_clip_max,
            )

        unclipped_loss = -advantages * ratio
        clipped_loss = -advantages * torch.clamp(
            ratio,
            1.0 - clip_range,
            1.0 + clip_range,
        )
        clip_frac = torch.mean((torch.abs(ratio - 1.0) > clip_range).float())
        policy_loss = (
            torch.mean(torch.maximum(unclipped_loss, clipped_loss))
            / args.gradient_accumulation_steps
        )
        loss = policy_loss + args.kl_coeff * kl_loss

        torch.cuda.empty_cache()

        loss.backward()

        avg_loss = loss.detach().clone()
        dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
        total_loss += avg_loss.item()

        avg_policy_loss = policy_loss.detach().clone()
        dist.all_reduce(avg_policy_loss, op=dist.ReduceOp.AVG)
        policy_total_loss += avg_policy_loss.item()

        avg_kl_loss = kl_loss.detach().clone()
        dist.all_reduce(avg_kl_loss, op=dist.ReduceOp.AVG)
        kl_total_loss += avg_kl_loss.item()

        avg_clip_frac = clip_frac.detach().clone() / len(samples_batched_list)
        dist.all_reduce(avg_clip_frac, op=dist.ReduceOp.AVG)
        total_clip_frac += avg_clip_frac.item()

        avg_ratio = ratio.detach().clone().mean() / len(samples_batched_list)
        dist.all_reduce(avg_ratio, op=dist.ReduceOp.AVG)
        total_ratio += avg_ratio.item()

        avg_surrogate = old_surrogates.detach().clone().mean() / len(
            samples_batched_list
        )
        dist.all_reduce(avg_surrogate, op=dist.ReduceOp.AVG)
        total_avg_surrogate += avg_surrogate.item()

        if (i + 1) % args.gradient_accumulation_steps == 0:
            grad_norm = transformer.clip_grad_norm_(max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
        dist.barrier()

        if dist.get_rank() == 0:
            meta_optimize_sampling_time = time.time() - meta_optimize_sampling_time
            optimize_sampling_time += meta_optimize_sampling_time
            main_print(
                f"##### Optimize sampling time per step: {optimize_sampling_time / (i + 1)} seconds"
            )

        if dist.get_rank() == 0:
            print("clip fraction", total_clip_frac)
            print("ratio", total_ratio)

    gathered_multi_reward_res = {}
    for model_name, model_rewards in gathered_multi_reward.items():
        gathered_multi_reward_res[model_name] = model_rewards.mean().item()
    gathered_reward_res = gathered_reward.mean().item()
    total_loss /= num_minibatches
    policy_total_loss /= num_minibatches
    kl_total_loss /= num_minibatches

    return (
        total_loss,
        grad_norm.item(),
        policy_total_loss,
        kl_total_loss,
        total_clip_frac,
        total_ratio,
        gathered_reward_res,
        gathered_multi_reward_res,
        total_avg_surrogate,
    )


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = True

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.cuda.current_device()
    if args.seed is not None:
        set_seed(args.seed + rank)

    if rank <= 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(f"{args.output_dir}/{args.experiment_name}", exist_ok=True)
        args_dict = vars(args)
        run_id = wandb.util.generate_id()
        args_dict["wandb_id"] = run_id
        with open(f"{args.output_dir}/{args.experiment_name}/args.json", "w") as f:
            json.dump(args_dict, f, indent=4)

    reward_models = []
    if args.reward_model == "hpsv2":
        reward_models.append(
            HPSClipRewardModel(
                device=device,
                clip_ckpt_path=args.hps_clip_path,
                hps_ckpt_path=args.hps_path,
            )
        )
    elif args.reward_model == "image_reward":
        reward_models.append(
            ImageRewardModel(
                model_name=args.image_reward_path,
                device=device,
                med_config=args.image_reward_med_config,
                http_proxy=args.image_reward_http_proxy,
                https_proxy=args.image_reward_https_proxy,
            )
        )
    elif args.reward_model == "open_clip_score":
        reward_models.append(
            OpenCLIPScoreRewardModel(
                clip_model_path=args.open_clip_score_path,
                device=device,
            )
        )
    elif args.reward_model == "pick_score":
        reward_models.append(
            PickScoreRewardModel(
                device=device,
                http_proxy=args.pick_score_http_proxy,
                https_proxy=args.pick_score_https_proxy,
                norm_type=args.pick_score_norm_type,
            )
        )
    elif args.reward_model == "unified_reward":
        unified_reward_urls = args.unified_reward_url.split(",")
        num_urls = len(unified_reward_urls)
        ur_url_idx = rank % num_urls
        ur_url = unified_reward_urls[ur_url_idx]
        print(f"Rank {rank} using unified-reward URL: {ur_url}")
        reward_models.append(
            UnifiedRewardModel(
                api_url=ur_url,
                default_question_type=args.unified_reward_default_question_type,
                num_workers=args.unified_reward_num_workers,
            )
        )
    elif args.reward_model == "geneval":
        reward_models.append(
            GenEvalRewardModel(
                url=args.geneval_url,
            )
        )
    elif args.reward_model == "ocr":
        reward_models.append(OCRRewardModel())

    elif args.reward_model == "multi_reward":
        reward_models.append(
            HPSClipRewardModel(
                device=device,
                clip_ckpt_path=args.hps_clip_path,
                hps_ckpt_path=args.hps_path,
            )
        )
        reward_models.append(
            ImageRewardModel(
                model_name=args.image_reward_path,
                device=device,
                med_config=args.image_reward_med_config,
                http_proxy=args.image_reward_http_proxy,
                https_proxy=args.image_reward_https_proxy,
            )
        )
        reward_models.append(
            PickScoreRewardModel(
                device=device,
                http_proxy=args.pick_score_http_proxy,
                https_proxy=args.pick_score_https_proxy,
                norm_type=args.pick_score_norm_type,
            )
        )
        if args.unified_reward_url is not None:
            unified_reward_urls = args.unified_reward_url.split(",")
            num_urls = len(unified_reward_urls)
            ur_url_idx = rank % num_urls
            ur_url = unified_reward_urls[ur_url_idx]
            print(f"Rank {rank} using unified-reward URL: {ur_url}")
            reward_models.append(
                UnifiedRewardModel(
                    api_url=ur_url,
                    default_question_type=args.unified_reward_default_question_type,
                    num_workers=args.unified_reward_num_workers,
                )
            )
    else:
        raise ValueError(f"Unsupported reward model: {args.reward_model}")

    reward_weights = {}
    for model in reward_models:
        model_name = type(model).__name__
        if model_name == "HPSClipRewardModel":
            weight = args.hps_weight
        elif model_name == "OpenCLIPScoreRewardModel":
            weight = args.open_clip_score_weight
        elif model_name == "ImageRewardModel":
            weight = args.image_reward_weight
        elif model_name == "UnifiedRewardModel":
            weight = args.unified_reward_weight
        elif model_name == "PickScoreRewardModel":
            weight = args.pick_score_weight
        elif model_name == "CLIPScoreRewardModel":
            weight = args.clip_score_weight
        elif model_name == "GenEvalRewardModel":
            weight = args.geneval_weight
        elif model_name == "OCRRewardModel":
            weight = args.ocr_weight
        else:
            weight = 1.0
        reward_weights[model_name] = weight

    total_weight = sum(reward_weights.values())
    if total_weight > 0:
        reward_weights = {k: v / total_weight for k, v in reward_weights.items()}
    else:
        print("No reward models activated or all weights are 0!")
        reward_weights = {
            type(model).__name__: 1.0 / len(reward_models) for model in reward_models
        }

    print(f"reward_weights: {reward_weights}")

    main_print(f"--> loading model from {args.pretrained_model_name_or_path}")

    transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=torch.float32,
    )

    fsdp_kwargs, no_split_modules = get_dit_fsdp_kwargs(
        transformer,
        args.fsdp_sharding_strategy,
        args.use_lora,
        args.use_cpu_offload,
        args.master_weight_type,
    )

    if args.use_lora:
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=LORA_TARGET_MODULES,
        )
        transformer = get_peft_model(transformer, transformer_lora_config)

    transformer = FSDP(
        transformer,
        **fsdp_kwargs,
    )

    if args.gradient_checkpointing:
        apply_fsdp_checkpointing(
            transformer, no_split_modules, args.selective_checkpointing
        )

    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    ).to(device)

    main_print(
        f"--> Initializing FSDP with sharding strategy: {args.fsdp_sharding_strategy}"
    )
    main_print(f"--> model loaded")

    transformer.train()

    params_to_optimize = transformer.parameters()
    params_to_optimize = list(filter(lambda p: p.requires_grad, params_to_optimize))

    optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    init_steps = 0
    main_print(f"optimizer: {optimizer}")

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=1000000,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
        last_epoch=init_steps - 1,
    )

    geneval_enabled = args.reward_model == "geneval"
    train_dataset = LatentDataset(args.data_json_path, geneval_enabled)
    sampler = DistributedSampler(
        train_dataset,
        rank=rank,
        num_replicas=world_size,
        shuffle=True,
        seed=args.sampler_seed,
    )

    train_dataloader = DataLoader(
        train_dataset,
        sampler=sampler,
        collate_fn=latent_collate_function,
        pin_memory=True,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=True,
    )

    if rank <= 0:
        wandb.init(
            project=args.wandb_project,
            config=args,
            name=args.experiment_name,
            id=run_id,
        )

    main_print("***** Running training *****")
    main_print(f"  Num examples = {len(train_dataset)}")
    main_print(f"  Dataloader size = {len(train_dataloader)}")
    main_print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    main_print(
        f"  Total train batch size (w. data & sequence parallel, accumulation) = {args.train_batch_size * world_size}"
    )
    main_print(f"  Total optimization steps per epoch = {args.max_train_steps}")
    main_print(
        f"  Total training parameters per FSDP shard = {sum(p.numel() for p in transformer.parameters() if p.requires_grad) / 1e9} B"
    )
    main_print(f"  Master weight dtype: {transformer.parameters().__next__().dtype}")

    if args.resume_from_checkpoint:
        raise NotImplementedError("resume_from_checkpoint is not supported now.")

    progress_bar = tqdm(
        range(0, 100000),
        initial=init_steps,
        desc="Steps",
        disable=local_rank > 0,
    )

    loader = iter(train_dataloader)

    step_times = deque(maxlen=100)

    global_step = -1
    for epoch in range(1000000):
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

        for step in range(init_steps + 1, args.max_train_steps + 1):
            global_step += 1
            start_time = time.time()
            if step % args.checkpointing_steps == 0:
                save_checkpoint(
                    transformer,
                    rank,
                    f"{args.output_dir}/{args.experiment_name}",
                    step,
                    epoch,
                )

                dist.barrier()

            (
                loss,
                grad_norm,
                policy_loss,
                kl_loss,
                clip_frac,
                ratio,
                reward,
                multi_reward,
                avg_surrogate,
            ) = train_one_step(
                args,
                device,
                transformer,
                vae,
                reward_models,
                optimizer,
                lr_scheduler,
                loader,
                args.max_grad_norm,
                global_step,
                reward_weights,
            )

            step_time = time.time() - start_time
            step_times.append(step_time)
            avg_step_time = sum(step_times) / len(step_times)

            progress_bar.set_postfix(
                {
                    "loss": f"{loss:.4f}",
                    "step_time": f"{step_time:.2f}s",
                    "grad_norm": grad_norm,
                }
            )
            progress_bar.update(1)
            if rank <= 0:
                log_dict = {
                    "train_loss": loss,
                    "policy_loss": policy_loss,
                    "kl_loss": kl_loss,
                    "clip_frac": clip_frac,
                    "ratio": ratio,
                    "avg_surrogate": avg_surrogate,
                    "learning_rate": lr_scheduler.get_last_lr()[0],
                    "step_time": step_time,
                    "avg_step_time": avg_step_time,
                    "grad_norm": grad_norm,
                    "epoch": epoch,
                }
                for model_name, model_rewards in multi_reward.items():
                    log_dict[f"reward_{model_name}"] = model_rewards
                log_dict["reward"] = reward

                wandb.log(log_dict, step=global_step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)

    # Data
    parser.add_argument("--data_json_path", type=str, required=True)
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=10,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str)

    # Model
    parser.add_argument(
        "--use_lora", action="store_true", default=False, help="whether to use lora"
    )

    # Training
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )

    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=10,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument(
        "--max_grad_norm", default=2.0, type=float, help="Max gradient norm."
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument("--selective_checkpointing", type=float, default=1.0)
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--use_cpu_offload",
        action="store_true",
        help="Whether to use CPU offload for param & gradient & optimizer states.",
    )

    parser.add_argument("--fsdp_sharding_strategy", default="full")

    # Learning rate schedule
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of cycles in the learning rate scheduler.",
    )
    parser.add_argument(
        "--lr_power",
        type=float,
        default=1.0,
        help="Power factor of the polynomial scheduler.",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.01, help="Weight decay to apply."
    )
    parser.add_argument(
        "--master_weight_type",
        type=str,
        default="fp32",
        help="Weight type to use - fp32 or bf16.",
    )

    # Sampling
    parser.add_argument(
        "--h",
        type=int,
        default=None,
        help="height",
    )
    parser.add_argument(
        "--w",
        type=int,
        default=None,
        help="width",
    )
    parser.add_argument(
        "--sampling_steps",
        type=int,
        default=None,
        help="sampling steps",
    )
    parser.add_argument(
        "--sampler_seed",
        type=int,
        default=None,
        help="seed of sampler",
    )
    parser.add_argument(
        "--num_generations",
        type=int,
        default=16,
        help="num_generations per prompt",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=1.0,
        help="shift for timestep scheduler",
    )
    parser.add_argument(
        "--clip_range",
        type=float,
        default=1e-4,
        help="clip range for grpo",
    )
    parser.add_argument(
        "--adv_clip_max",
        type=float,
        default=5.0,
        help="clipping advantage",
    )

    # GRPO
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="test",
        help="experiment name, used for saving images and logs",
    )
    parser.add_argument(
        "--kl_coeff",
        type=float,
        default=0.01,
        help="coefficient for KL loss",
    )

    # Reward model
    parser.add_argument(
        "--reward_model",
        type=str,
        default="hpsv2",
        choices=[
            "hpsv2",
            "open_clip_score",
            "image_reward",
            "pick_score",
            "unified_reward",
            "geneval",
            "ocr",
            "multi_reward",
        ],
        help="reward model to use",
    )
    parser.add_argument(
        "--hps_path",
        type=str,
        default="hps_ckpt/HPS_v2.1_compressed.pt",
        help="path to load hps reward model",
    )
    parser.add_argument(
        "--hps_clip_path",
        type=str,
        default="hps_ckpt/open_clip_pytorch_model.bin",
        help="path to load hps clip model",
    )
    parser.add_argument(
        "--open_clip_score_path",
        type=str,
        default="hf-hub:apple/DFN5B-CLIP-ViT-H-14-384",
        help="clip model type",
    )
    parser.add_argument(
        "--image_reward_path",
        type=str,
        default="./image_reward_ckpt/ImageReward.pt",
        help="path to load image reward model",
    )
    parser.add_argument(
        "--image_reward_med_config",
        type=str,
        default="./image_reward_ckpt/med_config.json",
        help="path to load image reward model med config",
    )
    parser.add_argument(
        "--image_reward_http_proxy",
        type=str,
        default=None,
        help="http proxy for image reward model",
    )
    parser.add_argument(
        "--image_reward_https_proxy",
        type=str,
        default=None,
        help="https proxy for image reward model",
    )
    parser.add_argument(
        "--pick_score_http_proxy",
        type=str,
        default=None,
        help="http proxy for pick score reward model",
    )
    parser.add_argument(
        "--pick_score_https_proxy",
        type=str,
        default=None,
        help="https proxy for pick score reward model",
    )
    parser.add_argument(
        "--unified_reward_url",
        type=str,
        default=None,
        help="API URL for the unified reward model",
    )
    parser.add_argument(
        "--unified_reward_default_question_type",
        type=str,
        default=None,
        help="Default question type for the unified reward model",
    )
    parser.add_argument(
        "--unified_reward_num_workers",
        type=int,
        default=1,
        help="Number of workers for the unified reward model",
    )
    parser.add_argument(
        "--geneval_url",
        type=str,
        default=None,
        help="URL for the geneval reward model",
    )
    parser.add_argument(
        "--multi_reward_mix",
        type=str,
        default="advantage_aggr",
        choices=["advantage_aggr", "reward_aggr"],
        help="How to mix multiple rewards",
    )
    parser.add_argument(
        "--hps_weight",
        type=float,
        default=1.0,
        help="weight for hps reward model",
    )
    parser.add_argument(
        "--open_clip_score_weight",
        type=float,
        default=1.0,
        help="weight for open clip score reward model",
    )
    parser.add_argument(
        "--clip_score_weight",
        type=float,
        default=1.0,
        help="weight for clip score reward model",
    )
    parser.add_argument(
        "--image_reward_weight",
        type=float,
        default=1.0,
        help="weight for image reward model",
    )
    parser.add_argument(
        "--pick_score_weight",
        type=float,
        default=1.0,
        help="weight for pick score reward model",
    )
    parser.add_argument(
        "--unified_reward_weight",
        type=float,
        default=1.0,
        help="weight for unified reward model",
    )
    parser.add_argument(
        "--geneval_weight",
        type=float,
        default=1.0,
        help="weight for geneval reward model",
    )

    parser.add_argument(
        "--ocr_weight",
        type=float,
        default=1.0,
        help="weight for OCR reward model",
    )

    # DPM-Solver
    parser.add_argument(
        "--dpm_algorithm_type",
        type=str,
        default="null",
        choices=["null", "dpmsolver", "dpmsolver++"],
        help="null means no DPM-Solver, dpmsolver means DPM-Solver, dpmsolver++ means DPM-Solver++",
    )
    parser.add_argument(
        "--dpm_solver_order",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Order of the DPM-Solver method. 1 is default DDIM (FM Sampling)",
    )
    parser.add_argument(
        "--dpm_solver_type",
        type=str,
        default="heun",
        choices=["heun", "midpoint"],
        help="when dpm_solver_order is 2, the type of DPM-Solver method.",
    )

    # Logging
    parser.add_argument(
        "--wandb_key",
        type=str,
        default=None,
        help="Wandb API key for logging. If not provided, will not log to Wandb.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="grpo",
        help="Wandb project name.",
    )

    # Batch sizes
    parser.add_argument(
        "--rollout_batch_size",
        type=int,
        default=1,
        help="Batch size for rollout",
    )
    parser.add_argument(
        "--optim_batch_size",
        type=int,
        default=1,
        help="Batch size for optimization",
    )
    parser.add_argument(
        "--decode_batch_size",
        type=int,
        default=1,
        help="Batch size for decoding",
    )
    parser.add_argument(
        "--grpo_samples",
        type=int,
        default=10,
        help="Nmc for GRPO",
    )
    parser.add_argument(
        "--eps_pred",
        action="store_true",
        default=False,
        help="whether to use eps prediction for GRPO",
    )
    parser.add_argument(
        "--advantage_std",
        type=str,
        default="batch",
        choices=["batch", "group"],
        help="whether to use batch std for advantage computation",
    )
    parser.add_argument(
        "--grpo_init_same",
        type=str,
        default="none",
        choices=["batch", "minibatch", "group", "none"],
        help="whether to share timestep-noise pairs",
    )
    parser.add_argument(
        "--stratified_sampling",
        action="store_true",
        default=False,
        help="whether to use stratified sigma sampling",
    )
    parser.add_argument(
        "--optim_steps",
        type=int,
        default=25,
        help="optim steps",
    )
    parser.add_argument(
        "--adv_soft_clip",
        action="store_true",
        default=False,
        help="whether to use soft clipping for advantages",
    )
    parser.add_argument(
        "--self_normalize",
        action="store_true",
        default=False,
        help="whether to self normalize the surrogate",
    )
    parser.add_argument(
        "--x0_pred",
        action="store_true",
        default=False,
        help="whether to use x0 prediction for GRPO",
    )
    parser.add_argument(
        "--advantage_mean",
        type=str,
        default="group",
        choices=["batch", "group"],
        help="whether to use batch mean for advantage computation",
    )
    parser.add_argument(
        "--lower_adv_clip_max",
        type=float,
        default=None,
        help="lower clip max for advantages",
    )
    parser.add_argument(
        "--upper_adv_clip_max",
        type=float,
        default=None,
        help="upper clip max for advantages",
    )
    parser.add_argument(
        "--pick_score_norm_type",
        type=str,
        default="diffusionnft",
        choices=["mixgrpo", "diffusionnft", "none"],
        help="norm type for pick score reward model",
    )

    args = parser.parse_args()
    wandb.login(key=args.wandb_key)

    if args.image_reward_http_proxy == "None":
        args.image_reward_http_proxy = None
    if args.image_reward_https_proxy == "None":
        args.image_reward_https_proxy = None
    if args.pick_score_http_proxy == "None":
        args.pick_score_http_proxy = None
    if args.pick_score_https_proxy == "None":
        args.pick_score_https_proxy = None
    if args.unified_reward_url == "None":
        args.unified_reward_url = None

    main(args)
