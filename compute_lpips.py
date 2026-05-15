"""
Вычисление LPIPS для каузальных интервенций: 6 признаков × 4 временных окна × N промптов.
Используется для количественной верификации гипотезы Г2.

Запуск:
    python compute_lpips.py

Результат сохраняется в lpips_results.csv
"""

import os, sys, csv
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import h5py
import lpips
from functools import partial
from PIL import Image

from SDLens import HookedStableDiffusionXLPipeline
from SAE import SparseAutoencoder
from utils import TimedHook, add_feature

# ── Конфигурация ──────────────────────────────────────────────────────────────

SEED        = 42
N_STEPS     = 8
GUIDANCE    = 0.0
SCALE       = 10.0          # коэффициент вмешательства s
N_PROMPTS   = 20            # сколько промптов из датасета использовать
PROMPT_IDXS = list(range(0, 150, 150 // N_PROMPTS))[:N_PROMPTS]   # равномерная выборка

WINDOWS = {
    "early": [0, 1],
    "mid":   [2, 3, 4, 5],
    "late":  [6, 7],
    "all":   list(range(8)),
}

# Признаки: (block_code, feature_idx, cluster)
# 4 признака × 3 кластера × 1 на блок, seed=42
FEATURES = [
    ("down.2.1", 3476, 0),
    ("mid.0",    1094, 0),
    ("up.0.0",    133, 0),
    ("up.0.1",   4179, 0),
    ("down.2.1", 2538, 1),
    ("mid.0",    1684, 1),
    ("up.0.0",   1210, 1),
    ("up.0.1",    789, 1),
    ("down.2.1",  831, 2),
    ("mid.0",    3569, 2),
    ("up.0.0",    807, 2),
    ("up.0.1",   4982, 2),
]

CODE_TO_BLOCK = {
    "down.2.1": "unet.down_blocks.2.attentions.1",
    "mid.0":    "unet.mid_block.attentions.0",
    "up.0.1":   "unet.up_blocks.0.attentions.1",
    "up.0.0":   "unet.up_blocks.0.attentions.0",
}

SAE_PATHS = {
    "down.2.1": "checkpoints/unet.down_blocks.2.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
    "mid.0":    "checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
    "up.0.1":   "checkpoints/unet.up_blocks.0.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
    "up.0.0":   "checkpoints/unet.up_blocks.0.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
}

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "lpips_results.csv")
H5_PATH    = os.path.join(os.path.dirname(__file__), "dynamics_data_150prompts_8steps.h5")

# ── Загрузка ──────────────────────────────────────────────────────────────────

def load_pipeline_and_saes(device):
    print("Загружаю pipeline...")
    pipe = HookedStableDiffusionXLPipeline.from_pretrained(
        "stabilityai/sdxl-turbo",
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    print("Загружаю SAE...")
    saes = {}
    for code, path in SAE_PATHS.items():
        sae = SparseAutoencoder.load_from_disk(path).to(device)
        saes[code] = sae
    return pipe, saes


def load_prompts():
    with h5py.File(H5_PATH, "r") as f:
        all_prompts = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in f["prompts"][:]
        ]
    return [all_prompts[i] for i in PROMPT_IDXS]


# ── Генерация ─────────────────────────────────────────────────────────────────

def gen_image(pipe, prompt, position_hook_dict=None):
    """Генерирует изображение (с хуками или без)."""
    out = pipe.run_with_hooks(
        prompt,
        position_hook_dict=position_hook_dict or {},
        num_inference_steps=N_STEPS,
        guidance_scale=GUIDANCE,
        generator=torch.Generator(device="cuda").manual_seed(SEED),
    )
    return out.images[0]


def gen_baseline_with_cache(pipe, prompt):
    """Baseline + кэш активаций для шага 0 по всем нужным блокам."""
    blocks = [CODE_TO_BLOCK[c] for c in {code for code, _, _ in FEATURES}]
    out, cache = pipe.run_with_cache(
        prompt,
        positions_to_cache=blocks,
        num_inference_steps=N_STEPS,
        guidance_scale=GUIDANCE,
        generator=torch.Generator(device="cuda").manual_seed(SEED),
        save_input=True,
        save_output=True,
    )
    return out.images[0], cache


def get_activation_map(cache, code, feature_idx):
    """Извлекает пространственную карту активации признака на шаге 0."""
    block = CODE_TO_BLOCK[code]
    # cache["output"][block] shape: (1, T, C, H, W)
    diff = cache["output"][block][:, 0] - cache["input"][block][:, 0]  # (1,C,H,W)
    diff = diff.permute(0, 2, 3, 1)  # (1,H,W,C)
    sae_device = next(iter(pipe_global.pipe.parameters())).device  # not ideal but works below
    return diff, feature_idx


# ── LPIPS ─────────────────────────────────────────────────────────────────────

def pil_to_tensor(img):
    """PIL Image → torch tensor [-1, 1] для lpips."""
    arr = np.array(img).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


# ── Главный цикл ──────────────────────────────────────────────────────────────

def main():
    global pipe_global

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")

    pipe, saes = load_pipeline_and_saes(device)
    pipe_global = pipe

    loss_fn = lpips.LPIPS(net="vgg").to(device)
    loss_fn.eval()

    prompts = load_prompts()
    print(f"Промптов: {len(prompts)}")
    print(f"Признаков: {len(FEATURES)}")
    print(f"Окон: {len(WINDOWS)}")
    print(f"Всего генераций: {len(prompts)} × (1 baseline + {len(FEATURES)} × {len(WINDOWS)} интервенций) = "
          f"{len(prompts) * (1 + len(FEATURES) * len(WINDOWS))}")

    results = []

    for p_idx, (prompt_idx, prompt) in enumerate(zip(PROMPT_IDXS, prompts)):
        print(f"\n── Промпт {p_idx+1}/{len(prompts)} (idx={prompt_idx}) ──")
        print(f"   {prompt[:70]}...")

        # 1. Baseline
        baseline_img = gen_image(pipe, prompt)

        for code, feat_idx, cluster in FEATURES:
            block = CODE_TO_BLOCK[code]
            sae   = saes[code]

            for win_name, win_steps in WINDOWS.items():
                # add_feature: добавляет SCALE * d_f равномерно по всем позициям
                hook_fn = partial(add_feature, sae, feat_idx, SCALE)
                timed = TimedHook(hook_fn, total_steps=N_STEPS, apply_at_steps=win_steps)
                int_img = gen_image(pipe, prompt, position_hook_dict={block: timed})

                # LPIPS
                t_base = pil_to_tensor(baseline_img).to(device)
                t_int  = pil_to_tensor(int_img).to(device)
                with torch.no_grad():
                    score = loss_fn(t_base, t_int).item()

                results.append({
                    "prompt_idx": prompt_idx,
                    "block":      code,
                    "feature":    feat_idx,
                    "cluster":    cluster,
                    "window":     win_name,
                    "lpips":      round(score, 6),
                })
                print(f"   {code} f{feat_idx} cl={cluster}  {win_name:5s}  LPIPS={score:.4f}")

    # Сохраняем
    fieldnames = ["prompt_idx", "block", "feature", "cluster", "window", "lpips"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nСохранено: {OUTPUT_CSV}  ({len(results)} строк)")

    # Краткая сводка по кластерам
    print("\n── Средний LPIPS по кластерам и окнам ──")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in results:
        agg[(r["cluster"], r["window"])].append(r["lpips"])
    for cl in sorted({r["cluster"] for r in results}, key=str):
        row = f"Кластер {cl}: "
        for win in ["early", "mid", "late", "all"]:
            vals = agg[(cl, win)]
            row += f"{win}={np.mean(vals):.4f}  "
        print(row)


if __name__ == "__main__":
    main()
