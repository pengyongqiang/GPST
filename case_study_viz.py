#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Case Study Visualization (PDF only, save to ./picture, Chinese guaranteed)

Key change:
- Use FontProperties(fname=<TTC path>) directly, instead of relying on matplotlib font discovery.
- This bypasses conda/matplotlib not seeing system font families.
- Embed TrueType fonts into PDF for portability.

Run:
  /home/ubuntu/miniconda3/bin/conda run -n prompt --no-capture-output \
  python /home/ubuntu/project/prompt_leaning/case_study_viz.py --out_dir ./picture
"""

import os
import argparse
import importlib.util
from typing import List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.font_manager import FontProperties


# ======================= CLI =======================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_script", type=str,
                    default="/home/ubuntu/project/prompt_leaning/main.py",
                    help="Path to your main.py")
    ap.add_argument("--workdir", type=str,
                    default="/home/ubuntu/project/prompt_leaning/runs/three_stage",
                    help="Workdir used by main.py")
    ap.add_argument("--out_dir", type=str, default="picture",
                    help="Output directory (relative or absolute). Default: ./picture")
    ap.add_argument("--max_tokens", type=int, default=140,
                    help="Max tokens shown on each axis in heatmap.")
    ap.add_argument("--font_file", type=str,
                    default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    help="CJK font file path (.ttf/.otf/.ttc). Default uses system Noto TTC.")
    ap.add_argument("--debug", action="store_true",
                    help="Print debug info.")
    return ap.parse_args()


# ======================= Matplotlib PDF settings =======================

def configure_pdf_embedding():
    # Embed TrueType fonts into PDF so Chinese works on local machine as well.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.unicode_minus"] = False


# ======================= LOAD main.py =======================

def load_module_from_path(path: str):
    spec = importlib.util.spec_from_file_location("gpst_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    return mod


# ======================= TOKEN/ATTN UTILS =======================

def pretty_token(t: str) -> str:
    return t.replace("##", "").replace("▁", "")


@torch.no_grad()
def extract_last_attn_headavg(encoder, input_ids, attention_mask):
    out = encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        return_dict=True,
    )
    return out.attentions[-1][0].mean(dim=0).detach().cpu().numpy()


def crop_to_valid(attn, tokens: List[str], mask):
    L = int(mask[0].sum().item())
    return attn[:L, :L], tokens[:L]


def find_first_sep(tokens: List[str]) -> Optional[int]:
    for i, t in enumerate(tokens):
        if t == "[SEP]":
            return i
    return None


def find_span(tokens: List[str], term: str) -> Optional[Tuple[int, int]]:
    if not term:
        return None
    ts = [pretty_token(t) for t in tokens]
    for i, x in enumerate(ts):
        if x == term:
            return (i, i)
    chars = list(term)
    for i in range(len(ts) - len(chars) + 1):
        if ts[i:i + len(chars)] == chars:
            return (i, i + len(chars) - 1)
    return None


# ======================= PLOT =======================

def plot_heatmap_pdf(attn, tokens, title, out_pdf_path,
                     fp: Optional[FontProperties],
                     max_tokens: int,
                     sep1: Optional[int],
                     highlight_term: str):
    L = min(len(tokens), max_tokens)
    attn = attn[:L, :L]
    tokens = tokens[:L]

    fig, ax = plt.subplots(figsize=(7.6, 6.2), constrained_layout=True)
    im = ax.imshow(attn, aspect="auto", interpolation="nearest")

    # Title (Chinese-safe)
    if fp is not None:
        ax.set_title(title, fontsize=12, fontproperties=fp)
    else:
        ax.set_title(title, fontsize=12)

    # [SEP] split lines
    if sep1 is not None and sep1 < L:
        ax.axvline(sep1 + 0.5, linewidth=1.2)
        ax.axhline(sep1 + 0.5, linewidth=1.2)

    # ticks
    step = max(1, L // 35)
    ax.set_xticks(list(range(0, L, step)))
    ax.set_yticks(list(range(0, L, step)))
    xt = [pretty_token(x) for x in tokens[::step]]
    yt = [pretty_token(y) for y in tokens[::step]]

    if fp is not None:
        ax.set_xticklabels(xt, rotation=90, fontsize=7, fontproperties=fp)
        ax.set_yticklabels(yt, fontsize=7, fontproperties=fp)
    else:
        ax.set_xticklabels(xt, rotation=90, fontsize=7)
        ax.set_yticklabels(yt, fontsize=7)

    # highlight term span
    sp = find_span(tokens, highlight_term)
    if sp is not None:
        s, e = sp
        ax.axvspan(s - 0.5, e + 0.5, fill=False, linewidth=1.8)
        ax.axhspan(s - 0.5, e + 0.5, fill=False, linewidth=1.8)
        if fp is not None:
            ax.text(s, max(0, s - 2), f"俚语={highlight_term}", fontsize=9,
                    va="bottom", fontproperties=fp)
        else:
            ax.text(s, max(0, s - 2), f"Slur={highlight_term}", fontsize=9, va="bottom")

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    if fp is not None:
        cbar.set_label("注意力权重", fontproperties=fp)
    else:
        cbar.set_label("Attention Weight")

    fig.savefig(out_pdf_path, bbox_inches="tight")
    plt.close(fig)


# ======================= MAIN =======================

def main():
    args = parse_args()
    configure_pdf_embedding()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    out_a = os.path.join(out_dir, "fig_case_study_a.pdf")
    out_b1 = os.path.join(out_dir, "fig_case_study_b1.pdf")
    out_b2 = os.path.join(out_dir, "fig_case_study_b2.pdf")

    # Load font directly by FILE PATH (bypass matplotlib font discovery)
    fp = None
    if args.font_file and os.path.exists(args.font_file):
        fp = FontProperties(fname=args.font_file)
    else:
        # If font file missing, allow plotting but Chinese might be broken.
        fp = None

    if args.debug:
        print("[Font file]", args.font_file, "exists=", os.path.exists(args.font_file))

    # Load your main.py
    mod = load_module_from_path(args.base_script)
    cfg = mod.Config()
    cfg.workdir = args.workdir

    mod._load_gp_thresholds(cfg)
    mod.load_slang_lexicon(cfg)

    device = torch.device(cfg.device)

    encT = AutoModel.from_pretrained(cfg.model_path_T).to(device).eval()
    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)

    encA = AutoModel.from_pretrained(cfg.model_path_A).to(device).eval()
    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    mod._add_T_tokens(tokA, encA)

    # Cases
    CASE1_TEXT = "你这个南满。"
    HIGHLIGHT = "南满"

    CASE2_TEXT = "我对河南人没意见，但偷井盖的滚出中国。"
    ANCHOR1 = "河南人"
    ANCHOR2 = "偷井盖的"

    # (a) Stage-T
    slang_seg = mod.build_slang_seg_T(CASE1_TEXT, cfg)
    query = mod.T_QUERY + (" " + slang_seg if slang_seg else "")
    enc = tokT(query, CASE1_TEXT, return_tensors="pt",
               truncation=True, padding="max_length",
               max_length=cfg.T_max_length)
    enc = {k: v.to(device) for k, v in enc.items()}
    attn = extract_last_attn_headavg(encT, enc["input_ids"], enc["attention_mask"])
    tokens = tokT.convert_ids_to_tokens(enc["input_ids"][0])
    attn, tokens = crop_to_valid(attn, tokens, enc["attention_mask"])
    sep1 = find_first_sep(tokens)

    plot_heatmap_pdf(attn, tokens,
                     "(a) 案例一：南满（地域歧视谐音俚语，Stage-T）",
                     out_a, fp, args.max_tokens, sep1, HIGHLIGHT)
    print(f"[Saved] {out_a}")

    # Stage-A helper
    def run_stageA(anchor: str, out_pdf: str, title: str):
        pos = CASE2_TEXT.find(anchor)
        if pos < 0:
            raise ValueError(f"Anchor '{anchor}' not found.")
        marked = mod.insert_T_mark(CASE2_TEXT, (pos, pos + len(anchor), anchor))
        slang_seg_a = mod.build_slang_seg_A(CASE2_TEXT, anchor, cfg)
        query_a = f"找出针对{anchor}的攻击观点" + (" " + slang_seg_a if slang_seg_a else "")

        encA_in = tokA(query_a, marked, return_tensors="pt",
                       truncation=True, padding="max_length",
                       max_length=cfg.A_max_length)
        encA_in = {k: v.to(device) for k, v in encA_in.items()}
        attnA = extract_last_attn_headavg(encA, encA_in["input_ids"], encA_in["attention_mask"])
        tokensA = tokA.convert_ids_to_tokens(encA_in["input_ids"][0])
        attnA, tokensA = crop_to_valid(attnA, tokensA, encA_in["attention_mask"])
        sepA = find_first_sep(tokensA)

        plot_heatmap_pdf(attnA, tokensA, title, out_pdf,
                         fp, args.max_tokens, sepA, HIGHLIGHT)
        print(f"[Saved] {out_pdf}")

    run_stageA(ANCHOR1, out_b1, "(b1) 案例二：锚点 = 河南人（Stage-A）")
    run_stageA(ANCHOR2, out_b2, "(b2) 案例二：锚点 = 偷井盖的（Stage-A）")


if __name__ == "__main__":
    main()
