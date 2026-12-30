# Localizing Failures: Hallucination-Grounded Preference Learning for Faithful Generative Super-Resolution

This repository contains the official implementation of HSPO. Our paper has been accepted for presentation at ICLR 2027.

## Setup

```bash
conda create -n hspo python=3.12 pip -y
conda activate hspo
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Hallucination detection

Start [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) in a separate terminal.

```bash
conda create -n hspo-vllm python=3.12 pip -y
conda activate hspo-vllm
python -m pip install vllm==0.20.2
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Qwen3.6-27B \
  --served-model-name Qwen/Qwen3.6-27B --host 127.0.0.1 --port 18371 \
  --max-model-len 16384 --dtype bfloat16 --gpu-memory-utilization 0.79 --max-num-seqs 3 \
  --enforce-eager --limit-mm-per-prompt '{"image":3,"video":0}'
```

Score an aligned GT/SR pair. The AHS and per-region scores are saved to `runs/detection/404/report.json`.

```bash
python -m scripts.pipeline2 /path/to/gt.png /path/to/sr.png runs/detection/404 --seed 404
```

## Build preference pairs

For each scene, pair a 128×128 `lr.png` with an aligned 512×512 `gt.png`. Generate four candidates from the same LR image using different seeds with your chosen SR model.

For the C-FLUX example below, place [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) in `models/FLUX.1-dev/` and the [C-FLUX checkpoint](https://drive.google.com/drive/folders/1LVSwWbjJdn5Wxy79AwV5LdPX2S2Hotx1?usp=sharing) at `models/c-flux/model.safetensors`.

```bash
dir=/path/to/scene
for i in 1 2 3 4; do
  python -m scripts.infer_cflux --lr "$dir/lr.png" --sr "$dir/$i.png" --seed "$i" || break
done

name=$(basename "$dir")
for i in 1 2 3 4; do
  python -m scripts.pipeline "$dir/gt.png" "$dir/$i.png" "runs/$name/h$i" || break
done
python -m scripts.build_lsdir_dpo_pairs "$dir/gt.png" "$dir/lr.png" data/pairs \
  --name "$name" --sr "$dir"/{1,2,3,4}.png --reports "runs/$name"/h{1,2,3,4}
```

Each uniquely named scene adds up to six pairs to `data/pairs/pairs.jsonl`. Pair construction and training skip empty masks.

## Training and inference

Train both LoRA adapters with [configs/dpo.yaml](configs/dpo.yaml).

```bash
torchrun --standalone --nproc_per_node=2 -m scripts.train_dp2o_dpo
```

Run 4× super-resolution with C-FLUX or with the trained adapters. Both scripts default to `--seed 42`.

```bash
python -m scripts.infer_cflux --lr /path/to/lr.png --sr runs/base.png
python -m scripts.infer_lora --lr /path/to/lr.png --sr runs/hspo.png \
  --checkpoint runs/flux_dpo/hspo/checkpoint-500
```
