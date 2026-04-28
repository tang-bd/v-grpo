<div align="center">

# V-GRPO: Online Reinforcement Learning for Denoising Generative Models Is Easier than You Think

<p>
    <a href="https://arxiv.org/abs/2604.23380" target="_blank">
        <img alt="arXiv" src="https://img.shields.io/badge/arXiv-V--GRPO-red?logo=arxiv" height="20" />
    </a>
    <a href="https://huggingface.co/collections/ooutlierr/v-grpo-models" target="_blank">
        <img alt="HF model weights" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-V--GRPO-ffc107?color=ffc107&logoColor=white" height="20" />
    </a>
</p>

<p>
    <a href="https://tang-bd.github.io/" target="_blank"><b>Bingda Tang</b></a><sup>1,2*</sup> &middot;
    <a href="https://cs.stanford.edu/~yuhuiz/" target="_blank"><b>Yuhui Zhang</b></a><sup>1*</sup> &middot; 
    <a href="https://wxh1996.github.io/" target="_blank"><b>Xiaohan Wang</b></a><sup>1</sup> &middot; 
    <a href="https://jiayuanm.com/" target="_blank"><b>Jiayuan Mao</b></a><sup>3,4</sup> &middot; 
    <a href="https://people.csail.mit.edu/ludwigs/" target="_blank"><b>Ludwig Schmidt</b></a><sup>1</sup> &middot; 
    <a href="https://ai.stanford.edu/~syyeung/" target="_blank"><b>Serena Yeung-Levy</b></a><sup>1</sup>
</p>

<p>
    <sup>1</sup> Stanford University &emsp;
    <sup>2</sup> Tsinghua University &emsp;
    <sup>3</sup> Amazon FAR &emsp;
    <sup>4</sup> University of Pennsylvania
</p>

</div>

---

## Setup

### Installation

Create and activate a clean Conda environment, then install the required dependencies.

```bash
conda create -n v-grpo python=3.11.13 -y
conda activate v-grpo
git clone https://github.com/tang-bd/v-grpo.git
cd v-grpo
pip install -r requirements.txt --no-deps
```

### Model Preparation

Download all required base models and reward checkpoints before beginning training or evaluation. After downloading, be sure to update the local paths in the corresponding shell scripts to point to your new directories.

#### Base Models

- **FLUX.1-dev**
  ```bash
  huggingface-cli download --resume-download black-forest-labs/FLUX.1-dev --local-dir /path/to/flux/
  ```
- **SD 3.5 M**
  ```bash
  huggingface-cli download --resume-download stabilityai/stable-diffusion-3.5-medium --local-dir /path/to/sd/
  ```

#### Reward Models

- **GenEval:** Set up the reward server in a separate Conda environment by following the instructions in [reward-server](https://github.com/yifan123/reward-server).
- **HPSv2.1:**
  ```bash
  huggingface-cli download --resume-download xswu/HPSv2 HPS_v2.1_compressed.pt --local-dir /path/to/hps/
  huggingface-cli download --resume-download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin --local-dir /path/to/hps/
  ```
- **ImageReward:**
  ```bash
  huggingface-cli download --resume-download THUDM/ImageReward med_config.json --local-dir /path/to/image/reward/
  huggingface-cli download --resume-download THUDM/ImageReward ImageReward.pt --local-dir /path/to/image/reward/
  ```
- **UnifiedReward:** Deploy the server in a separate environment using either [vLLM](https://github.com/vllm-project/vllm) or [SGLang](https://github.com/sgl-project/sglang).
  - For *FLUX.1-dev* experiments: Use [CodeGoat24/UnifiedReward-qwen-7b](https://huggingface.co/CodeGoat24/UnifiedReward-qwen-7b):
  ```bash
  python -m vllm.entrypoints.openai.api_server \
  --model CodeGoat24/UnifiedReward-qwen-7b \
  --host 0.0.0.0 \
  --trust-remote-code \
  --served-model-name UnifiedReward \
  --port 18088
  ```
  - For *SD 3.5 M* experiments: Use [CodeGoat24/UnifiedReward-7b-v1.5](https://huggingface.co/CodeGoat24/UnifiedReward-7b-v1.5):
  ```bash
  python -m sglang.launch_server \
  --model-path CodeGoat24/UnifiedReward-7b-v1.5 \
  --port 17140 \
  --chat-template chatml-llava \
  --enable-p2p-check \
  --mem-fraction-static 0.85
  ```
- **Aesthetics:** 
  ```bash
  wget -P /path/to/aesthetics/ https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/refs/heads/main/sac+logos+ava1-l14-linearMSE.pth
  ```
- **OCR, PickScore, and CLIPScore:** Automatically downloaded when you launch training or evaluation.

### Data Preprocessing

We provide [precomputed text embeddings](https://huggingface.co/collections/ooutlierr/precomputed-text-embeddings) for training. To generate these embeddings yourself, run the scripts below.

```bash
# FLUX.1-dev
bash scripts/preprocess/preprocess_flux.sh

# SD 3.5 M
bash scripts/preprocess/preprocess_sd.sh

# SD 3.5 M (GenEval)
bash scripts/preprocess/preprocess_sd_geneval.sh
```

---

## Training

All training scripts are SLURM-compatible and use `torchrun` for distributed execution. You can adjust the GPU count, batch size, reward configuration, and other hyperparameters directly inside the selected script before launching.

```bash
# Example: FLUX multi-reward training
sbatch scripts/finetune/grpo:flux:multi.sh
```

---

## Inference

After training, run inference scripts to generate samples for qualitative checks or downstream evaluation.

```bash
# FLUX.1-dev
bash scripts/infer/infer_flux.sh

# SD 3.5 M
bash scripts/infer/infer_sd.sh

# SD 3.5 M (GenEval)
bash scripts/infer/infer_sd_geneval.sh
```

---

## Evaluation

- **FLUX.1-dev:** First, run the inference script on `./data/hpdv2/prompts_test.txt`, then launch evaluation:
  ```bash
  bash scripts/evaluate/eval_flux.sh
  ```
- **SD 3.5 M:** Run the evaluation script below:
  ```bash
  bash scripts/evaluate/eval_sd.sh

  # GenEval
  bash scripts/evaluate/eval_geneval.sh
  ```

---

## Citation

If you find our work useful for your your research and applications, please cite using this BibTeX:

```bibtex
@article{tang2026vgrpo,
    title={V-GRPO: Online Reinforcement Learning for Denoising Generative Models Is Easier than You Think}, 
    author={Bingda Tang and Yuhui Zhang and Xiaohan Wang and Jiayuan Mao and Ludwig Schmidt and Serena Yeung-Levy},
    year={2026},
    journal={arXiv preprint arXiv:2604.23380}, 
}
```