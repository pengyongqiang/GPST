# case_study_viz.py
# Export REAL attention maps and render readable PDFs (cropped by attention_mask, sparse ticks)
#
# Outputs:
#   picture/case_study_a.pdf
#   picture/case_study_b1.pdf
#   picture/case_study_b2.pdf

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transformers import AutoTokenizer, AutoModel


# =========================
# User Config (EDIT)
# =========================
WORKDIR = r"E:\我的论文\GPST\three_stage"  # contains stageT.pt / stageA.pt ...
BASE_MODEL_DIR = r"E:\pyworkplace\plm\hfl_chinese-roberta-wwm-ext-large"  # your PLM directory

OUT_DIR = "picture"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Special markers
MARK_TL, MARK_TR = "[T]", "[/T]"
MARK_AL, MARK_AR = "[A]", "[/A]"
MARK_SL, MARK_SR = "[S]", "[/S]"

T_QUERY = "找出这条评论中的被攻击目标"
A_QUERY_TMPL = "找出针对{t}的攻击观点"

MAX_LEN = 256
USE_LAST_N_LAYERS_AVG = 1     # 1=last layer; 4=avg last 4 layers
AVG_HEADS = True              # average heads

# Rendering controls (key for readability)
KEEP_MAX_TOKENS = 140         # crop to at most this many tokens AFTER removing pads
TICK_STEP = 1                 # show every k tokens on axes
TICK_FONT = 10                # tick label font size
TITLE_FONT = 16               # kept for compatibility, but title is removed below

# ---- NEW: explanatory text style (ONLY for axis labels + colorbar) ----
AX_LABEL_FONT = 16            # X/Y axis label font size (explanatory text)
AX_LABEL_BOLD = True          # bold X/Y axis labels
CBAR_LABEL_FONT = 16          # colorbar label font size
CBAR_TICK_FONT = 14           # colorbar tick label font size
CBAR_TICK_BOLD = True         # bold colorbar tick labels


# =========================
# Plot helpers
# =========================
def set_chinese_font():
    plt.rcParams["axes.unicode_minus"] = False
    candidates = [
        "SimHei", "Microsoft YaHei", "Noto Sans CJK SC",
        "Source Han Sans SC", "PingFang SC", "STHeiti",
        "WenQuanYi Zen Hei"
    ]
    plt.rcParams["font.sans-serif"] = candidates + plt.rcParams.get("font.sans-serif", [])


def normalize_01(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    a -= a.min()
    mx = a.max()
    return a if mx < 1e-12 else a / mx


def find_subseq(tokens: List[str], subseq: List[str]) -> Optional[Tuple[int, int]]:
    n, m = len(tokens), len(subseq)
    if m == 0 or m > n:
        return None
    for i in range(n - m + 1):
        if tokens[i:i+m] == subseq:
            return (i, i+m-1)
    return None


def locate_mark_span(tokens: List[str], left_mark: str, right_mark: str) -> Optional[Tuple[int, int]]:
    try:
        l = tokens.index(left_mark)
        r = tokens.index(right_mark, l + 1)
        return (l, r)
    except ValueError:
        return None


def crop_by_valid_len(tokens: List[str], attn: np.ndarray, valid_len: int, keep_max: int) -> Tuple[List[str], np.ndarray, int]:
    """
    Crop to non-pad valid_len from attention_mask, then optional keep_max.
    """
    valid_len = max(1, min(valid_len, len(tokens)))
    tokens = tokens[:valid_len]
    attn = attn[:valid_len, :valid_len]
    if keep_max is not None and valid_len > keep_max:
        tokens = tokens[:keep_max]
        attn = attn[:keep_max, :keep_max]
        valid_len = keep_max
    return tokens, attn, valid_len


def clip_highlights(highlights: List[Tuple[int, int, str]], max_len: int) -> List[Tuple[int, int, str]]:
    out = []
    for s, e, lab in highlights:
        if s is None or e is None:
            continue
        s = max(0, min(int(s), max_len - 1))
        e = max(0, min(int(e), max_len - 1))
        if s <= e:
            out.append((s, e, lab))
    return out


def plot_heatmap(tokens: List[str],
                 attn: np.ndarray,
                 out_pdf: str,
                 title: str,
                 highlights: List[Tuple[int, int, str]],
                 tick_step: int = 3,
                 tick_font: int = 10):
    """
    Readable heatmap:
    - no PADs (caller should crop)
    - sparse ticks
    - larger fonts
    """
    set_chinese_font()
    attn = normalize_01(attn)
    L = len(tokens)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(attn, interpolation="nearest", aspect="auto")

    # -------------------------
    # Title: REMOVED as requested
    # -------------------------
    # ax.set_title(title, fontsize=TITLE_FONT, pad=12)

    # -------------------------
    # Explanatory axis labels: bigger + bold
    # -------------------------
    ax_label_weight = "bold" if AX_LABEL_BOLD else "normal"
    ax.set_xlabel("Key tokens (attended-to)", fontsize=AX_LABEL_FONT, fontweight=ax_label_weight)
    ax.set_ylabel("Query tokens (attending-from)", fontsize=AX_LABEL_FONT, fontweight=ax_label_weight)

    idx = list(range(0, L, tick_step))
    ax.set_xticks(idx)
    ax.set_yticks(idx)
    ax.set_xticklabels([tokens[i] for i in idx], rotation=90, fontsize=tick_font)
    ax.set_yticklabels([tokens[i] for i in idx], fontsize=tick_font)

    for s, e, lab in highlights:
        ax.add_patch(Rectangle((-0.5, s - 0.5), L, e - s + 1,
                               fill=False, linewidth=2.0, alpha=0.95))
        ax.add_patch(Rectangle((s - 0.5, -0.5), e - s + 1, L,
                               fill=False, linewidth=2.0, alpha=0.95))
        # highlight annotation text (UNCHANGED per your instruction: only change explanatory labels/colorbar)
        ax.text(0.2, s - 0.9, lab, fontsize=11,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.80, linewidth=0.6))

    # -------------------------
    # Colorbar label + ticks: bigger + bold
    # -------------------------
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Attention (normalized)", fontsize=CBAR_LABEL_FONT, fontweight="bold")
    cbar.ax.tick_params(labelsize=CBAR_TICK_FONT)

    if CBAR_TICK_BOLD:
        for t in cbar.ax.get_yticklabels():
            t.set_fontweight("bold")

    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] saved {out_pdf}")


# =========================
# Checkpoint loading helpers
# =========================
def _extract_state_dict(ckpt) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict) and any(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        return ckpt["state_dict"]
    raise RuntimeError("Unrecognized checkpoint format (cannot find a state_dict).")


def _find_ckpt_vocab_size(state: Dict[str, torch.Tensor]) -> int:
    cands = [k for k in state.keys() if k.endswith("embeddings.word_embeddings.weight")]
    if not cands:
        cands = [k for k in state.keys() if k.endswith("word_embeddings.weight")]
    if not cands:
        raise RuntimeError("Cannot find word_embeddings.weight in checkpoint.")
    k = sorted(cands, key=len)[0]
    return int(state[k].shape[0])


def _suffix_map_state_to_base(base: torch.nn.Module,
                             state: Dict[str, torch.Tensor],
                             only_prefixes: Tuple[str, ...] = ("embeddings.", "encoder.", "pooler.")) -> Dict[str, torch.Tensor]:
    """
    Map ckpt->base by suffix matching, robust to unknown prefixes.
    """
    base_keys = list(base.state_dict().keys())
    ckpt_keys = list(state.keys())

    # pre-group ckpt keys by last segment for speed
    by_tail: Dict[str, List[str]] = {}
    for ck in ckpt_keys:
        tail = ck.split(".")[-1]
        by_tail.setdefault(tail, []).append(ck)

    mapped: Dict[str, torch.Tensor] = {}
    used_ck = set()

    for bk in base_keys:
        if only_prefixes and not bk.startswith(only_prefixes):
            continue
        tail = bk.split(".")[-1]
        candidates = by_tail.get(tail, [])
        end_matches = [ck for ck in candidates if re.sub(r"^module\.", "", ck).endswith(bk)]
        if not end_matches:
            continue
        end_matches = sorted(end_matches, key=lambda x: len(re.sub(r"^module\.", "", x)))
        chosen = end_matches[0]
        if chosen in used_ck:
            continue
        mapped[bk] = state[chosen]
        used_ck.add(chosen)

    return mapped


def load_encoder_with_ckpt(stage_pt_path: str,
                           base_model_dir: str,
                           device: str,
                           extra_tokens: List[str]) -> Tuple[AutoTokenizer, torch.nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    base = AutoModel.from_pretrained(base_model_dir).to(device)

    ckpt = torch.load(stage_pt_path, map_location="cpu")
    state = _extract_state_dict(ckpt)

    ckpt_vocab = _find_ckpt_vocab_size(state)
    cur_vocab = int(base.get_input_embeddings().weight.shape[0])
    if ckpt_vocab != cur_vocab:
        print(f"[VOCAB] resize embeddings {cur_vocab} -> {ckpt_vocab} to match {os.path.basename(stage_pt_path)}")
        base.resize_token_embeddings(ckpt_vocab)

    mapped = _suffix_map_state_to_base(base, state)
    missing, unexpected = base.load_state_dict(mapped, strict=False)
    print(f"[LOAD] {os.path.basename(stage_pt_path)} mapped_keys={len(mapped)} missing={len(missing)} unexpected={len(unexpected)}")

    # add your special tokens AFTER loading
    tokenizer.add_special_tokens({"additional_special_tokens": extra_tokens})
    base.resize_token_embeddings(len(tokenizer))
    return tokenizer, base


# =========================
# Attention extraction
# =========================
@torch.no_grad()
def get_attn_matrix(model: torch.nn.Module,
                    input_ids: torch.Tensor,
                    attention_mask: torch.Tensor,
                    use_last_n: int = 1,
                    avg_heads: bool = True) -> np.ndarray:
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
        return_dict=True
    )
    attns = out.attentions  # tuple: layers, each [B, H, L, L]

    if use_last_n <= 1:
        layers = [attns[-1][0]]  # [H, L, L]
    else:
        layers = [a[0] for a in attns[-use_last_n:]]  # list of [H, L, L]

    A = torch.stack(layers, dim=0).mean(dim=0)  # [H, L, L]
    if avg_heads:
        A = A.mean(dim=0)  # [L, L]
    else:
        A = A[0]  # head0
    return A.detach().cpu().numpy()


def encode_pair(tokenizer: AutoTokenizer, query: str, text: str, max_len: int = 256):
    enc = tokenizer(
        query,
        text,
        max_length=max_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    valid_len = int(attention_mask[0].sum().item())  # <-- core fix: remove PADs
    return input_ids, attention_mask, valid_len


# =========================
# Main
# =========================
def main():
    stageT_path = os.path.join(WORKDIR, "stageT.pt")
    stageA_path = os.path.join(WORKDIR, "stageA.pt")
    extra_tokens = [MARK_TL, MARK_TR, MARK_AL, MARK_AR, MARK_SL, MARK_SR]

    # Load encoders
    tok_T, enc_T = load_encoder_with_ckpt(stageT_path, BASE_MODEL_DIR, DEVICE, extra_tokens)
    tok_A, enc_A = load_encoder_with_ckpt(stageA_path, BASE_MODEL_DIR, DEVICE, extra_tokens)
    enc_T.eval()
    enc_A.eval()

    # -------- Fig7(a) --------
    text_a = "你这个南满。"
    slang_seg = f"{MARK_SL}南满|Region|‘南蛮’谐音侮辱南方地区人群{MARK_SR}"
    query_a = T_QUERY + "：" + slang_seg

    ids_a, mask_a, vlen_a = encode_pair(tok_T, query_a, text_a, max_len=MAX_LEN)
    attn_a = get_attn_matrix(enc_T, ids_a, mask_a, use_last_n=USE_LAST_N_LAYERS_AVG, avg_heads=AVG_HEADS)
    tokens_a = tok_T.convert_ids_to_tokens(ids_a[0].detach().cpu().tolist())

    # crop PADs + optional keep_max
    tokens_a, attn_a, L_a = crop_by_valid_len(tokens_a, attn_a, vlen_a, KEEP_MAX_TOKENS)

    highlights_a: List[Tuple[int, int, str]] = []
    span_s = locate_mark_span(tokens_a, MARK_SL, MARK_SR)
    if span_s:
        highlights_a.append((span_s[0], span_s[1], "Slang prompt [S]...[/S]"))
    span_nm = find_subseq(tokens_a, ["南", "满"])
    if span_nm:
        highlights_a.append((span_nm[0], span_nm[1], "Text span: 南满"))
    highlights_a = clip_highlights(highlights_a, L_a)

    plot_heatmap(
        tokens=tokens_a,
        attn=attn_a,
        out_pdf=os.path.join(OUT_DIR, "case_study_a.pdf"),
        title="Fig.7(a) Real last-layer self-attention (Stage-T) — Slang prompt case",
        highlights=highlights_a,
        tick_step=TICK_STEP,
        tick_font=TICK_FONT
    )

    # -------- Fig7(b1) --------
    raw_b = "我对河南人没意见，但偷井盖的滚出中国。"
    t1 = "河南人"
    marked_b1 = raw_b.replace(t1, f"{MARK_TL}{t1}{MARK_TR}", 1)
    query_b1 = A_QUERY_TMPL.format(t=t1)

    ids_b1, mask_b1, vlen_b1 = encode_pair(tok_A, query_b1, marked_b1, max_len=MAX_LEN)
    attn_b1 = get_attn_matrix(enc_A, ids_b1, mask_b1, use_last_n=USE_LAST_N_LAYERS_AVG, avg_heads=AVG_HEADS)
    tokens_b1 = tok_A.convert_ids_to_tokens(ids_b1[0].detach().cpu().tolist())

    tokens_b1, attn_b1, L_b1 = crop_by_valid_len(tokens_b1, attn_b1, vlen_b1, KEEP_MAX_TOKENS)

    highlights_b1: List[Tuple[int, int, str]] = []
    span_t1 = locate_mark_span(tokens_b1, MARK_TL, MARK_TR)
    if span_t1:
        highlights_b1.append((span_t1[0], span_t1[1], "Anchor: [T]河南人[/T]"))
    span_neu = find_subseq(tokens_b1, ["没", "意", "见"])
    if span_neu:
        highlights_b1.append((span_neu[0], span_neu[1], "Clause: 没意见"))
    highlights_b1 = clip_highlights(highlights_b1, L_b1)

    plot_heatmap(
        tokens=tokens_b1,
        attn=attn_b1,
        out_pdf=os.path.join(OUT_DIR, "case_study_b1.pdf"),
        title="Fig.7(b1) Real last-layer self-attention (Stage-A) — Anchor=河南人",
        highlights=highlights_b1,
        tick_step=TICK_STEP,
        tick_font=TICK_FONT
    )

    # -------- Fig7(b2) --------
    t2 = "偷井盖的"
    marked_b2 = raw_b.replace(t2, f"{MARK_TL}{t2}{MARK_TR}", 1)
    query_b2 = A_QUERY_TMPL.format(t=t2)

    ids_b2, mask_b2, vlen_b2 = encode_pair(tok_A, query_b2, marked_b2, max_len=MAX_LEN)
    attn_b2 = get_attn_matrix(enc_A, ids_b2, mask_b2, use_last_n=USE_LAST_N_LAYERS_AVG, avg_heads=AVG_HEADS)
    tokens_b2 = tok_A.convert_ids_to_tokens(ids_b2[0].detach().cpu().tolist())

    tokens_b2, attn_b2, L_b2 = crop_by_valid_len(tokens_b2, attn_b2, vlen_b2, KEEP_MAX_TOKENS)

    highlights_b2: List[Tuple[int, int, str]] = []
    span_t2 = locate_mark_span(tokens_b2, MARK_TL, MARK_TR)
    if span_t2:
        highlights_b2.append((span_t2[0], span_t2[1], "Anchor: [T]偷井盖的[/T]"))
    span_attack = find_subseq(tokens_b2, ["滚", "出", "中", "国"])
    if span_attack:
        highlights_b2.append((span_attack[0], span_attack[1], "Clause: 滚出中国"))
    highlights_b2 = clip_highlights(highlights_b2, L_b2)

    plot_heatmap(
        tokens=tokens_b2,
        attn=attn_b2,
        out_pdf=os.path.join(OUT_DIR, "case_study_b2.pdf"),
        title="Fig.7(b2) Real last-layer self-attention (Stage-A) — Anchor=偷井盖的",
        highlights=highlights_b2,
        tick_step=TICK_STEP,
        tick_font=TICK_FONT
    )

    print("\nDone. PDFs saved in ./picture/ (PADs removed; axes readable now).")


if __name__ == "__main__":
    main()
