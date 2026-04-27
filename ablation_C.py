# -*- coding: utf-8 -*-
"""
C组消融实验脚本（仅保留 train / eval 两个 CLI）

C3: Unconditioned Stage-A + Heuristic Pairing
- Stage-A 从 P(A|T,X) 改为 P(A|X)：不插入 [T] 标记、不使用“针对{t}”的 query
- 预测得到全局 A spans 后，通过距离启发式为每个 T 选择 top-k 最近的 A 作为候选 TA 对
- Stage-HG 训练/推理保持不变（仍使用 pair-aware unified group6）

注意：Stage-HG 本身不使用 RoPE/FGM（不适用）。
"""


import os, json, re, argparse, random
from typing import List, Tuple, Dict, Any
import numpy as np
from tqdm import tqdm
import jieba

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

try:
    from torch.optim import AdamW
except Exception:
    from transformers.optimization import AdamW


# ===================== Config =====================
class Config:
    # 预训练模型路径
    model_path_T = "plm/hfl_chinese-roberta-wwm-ext-large"
    model_path_A = "plm/hfl_chinese-roberta-wwm-ext-large"
    model_path_s2 = "plm/hfl_chinese-roberta-wwm-ext-large"

    # 数据路径
    train_path = "dataset/hate/train_fixed.json"
    test_path = "dataset/hate/test_fixed.json"
    slang_lex_path = "dataset/hate/annotated_lexicon.json"

    # 设备 & 随机种子
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42

    # -------- Stage-T 超参数（Target 抽取）--------
    T_max_length = 160
    T_bsz = 24
    T_epochs = 12
    T_lr = 1.5e-5
    T_warmup = 0.06
    T_wd = 0.01
    T_dropout = 0.1
    T_gp_head_size = 128
    T_gp_RoPE = True
    T_gp_threshold = 0.0
    T_grad_clip = 1.0
    T_use_fgm = True
    T_fgm_epsilon = 1.0
    T_use_slang = True

    # -------- Stage-A 超参数（Argument 抽取）--------
    A_max_length = 120
    A_bsz = 24
    A_epochs = 6
    A_lr = 1.5e-5
    A_warmup = 0.1
    A_wd = 0.01
    A_dropout = 0.25
    A_gp_head_size = 128
    A_gp_RoPE = True
    A_gp_threshold = 0.0
    A_grad_clip = 1.0
    A_use_fgm = True
    A_fgm_epsilon = 1.0
    A_use_slang = True
    perT_topk_A = 5

    # -------- C3 消融：Stage-A 是否条件化（默认 True=主实验）--------
    A_conditioned = True
    # -------- C3 消融：启发式配对 top-k（每个 T 选择最近 k 个 A）--------
    C3_pair_topk = 2

    # -------- Stage-HG (S2) 超参数（6 维 group 多标签分类）--------
    S2_max_length = 256
    S2_bsz = 24
    S2_epochs = 12
    S2_lr = 1.5e-5
    S2_warmup = 0.1
    S2_wd = 0.01
    S2_dropout = 0.1
    S2_grad_clip = 1.0
    S2_use_slang = True  # 仅 B1 会关闭

    # 俚语片段附加限制
    max_slang_hits_per_pair = 6
    max_slang_def_len = 256

    # S2 分组阈值：6 类（默认值；如果 workdir 下有 thresholds.json 会覆盖）
    thr_group6 = {
        "Gender": 0.50,
        "Racism": 0.50,
        "Region": 0.50,
        "LGBTQ": 0.45,
        "Others": 0.40,
        "non-hate": 0.60,
    }

    # ====== 固定：C组不消融 SPCD ======
    setting = "C3"
    use_query = True
    use_markers = True

    # 工作目录（按 setting 动态设置）
    workdir = "runs/ablations/C/C3"


# ===================== 常量 & 小工具 =====================
GROUP_LABELS6 = ["Gender", "Racism", "Region", "LGBTQ", "Others", "non-hate"]
GROUP2ID6 = {g: i for i, g in enumerate(GROUP_LABELS6)}

MARK_TL, MARK_TR = "[T]", "[/T]"
MARK_AL, MARK_AR = "[A]", "[/A]"
MARK_SL, MARK_SR = "[S]", "[/S]"

SLANG_LEXICON = None

T_QUERY_DEFAULT = "找出这条评论中的被攻击目标"
A_QUERY_DEFAULT = "找出这条评论中的攻击观点"
S2_QUERY_DEFAULT = "阅读带有[T]/[A]/[S]标记的文本，判断该样本属于哪些群体类别：Gender、Racism、Region、LGBTQ、Others 或 non-hate。"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _s(x):
    return json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else str(x)


def norm_group_6(g: str) -> str:
    g = (g or "").strip()
    mapping = {
        "Sexism": "Gender", "sexism": "Gender", "gender": "Gender", "Gender": "Gender",
        "Racism": "Racism", "racism": "Racism", "Race": "Racism", "race": "Racism",
        "Region": "Region", "region": "Region",
        "LGBTQ": "LGBTQ", "lgbtq": "LGBTQ",
        "others": "Others", "Others": "Others", "Other": "Others", "other": "Others",
        "non-hate": "non-hate", "nonhate": "non-hate", "non_hate": "non-hate", "non hate": "non-hate",
    }
    return mapping.get(g, "Others")


def load_json_array(path):
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        return json.load(f) if head == "[" else [json.loads(line) for line in f if line.strip()]


def prf1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-8, p + r)
    return p, r, f1


def build_gold_quads(entry):
    """构造 (T, A, h, group_str) 列表，至少返回一个 non-hate quad。"""
    out, i = [], 1
    while True:
        t_key, a_key, h_key, g_key = f"Q{i} Target", f"Q{i} Argument", f"Q{i} hateful", f"Q{i} Group"
        if all(k not in entry for k in [t_key, a_key, h_key, g_key]):
            break

        t = _s(entry.get(t_key, "")).strip() or "NULL"
        a = _s(entry.get(a_key, "")).strip() or "NULL"

        h = _s(entry.get(h_key, "")).strip().lower()
        if h not in {"hate", "non-hate"}:
            h = "non-hate" if "non" in h else "hate"

        raw_g = _s(entry.get(g_key, "")).strip()
        if not raw_g:
            groups = ["Others"]
        else:
            parts = re.split(r"[,\|]", raw_g)
            groups = []
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                groups.append(norm_group_6(p))
            if not groups:
                groups = ["Others"]

        if h == "non-hate":
            groups = ["non-hate"]
        else:
            groups = [g for g in groups if g != "non-hate"]
            if not groups:
                groups = ["Others"]

        out.append((t, a, h, "|".join(sorted(set(groups)))))
        i += 1

    if not out:
        out.append(("NULL", "NULL", "non-hate", "non-hate"))
    return out


# ===================== 对抗训练 FGM =====================
class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=1.0, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                if param.grad is None:
                    continue
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                if name in self.backup:
                    param.data = self.backup[name]
        self.backup = {}


# ===================== GlobalPointer Core =====================
class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, output_dim, merge_mode='add'):
        super().__init__()
        self.output_dim = output_dim
        self.merge_mode = merge_mode

    def forward(self, inputs):
        seq_len = inputs.shape[1]
        device = inputs.device
        position_ids = torch.arange(seq_len, dtype=torch.float, device=device)[None]
        indices = torch.arange(self.output_dim // 2, dtype=torch.float, device=device)
        indices = torch.pow(10000.0, -2 * indices / self.output_dim)
        embeddings = torch.einsum('bn,d->bnd', position_ids, indices)
        return embeddings


def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class GlobalPointer(nn.Module):
    def __init__(self, hidden_size, heads=1, head_size=64, use_rope=True):
        super().__init__()
        self.heads = heads
        self.head_size = head_size
        self.use_rope = use_rope
        self.dense = nn.Linear(hidden_size, heads * head_size * 2)
        if self.use_rope:
            self.rotary = SinusoidalPositionEmbedding(head_size, merge_mode='zero')

    def forward(self, inputs, mask=None):
        x = self.dense(inputs)
        batch_size, seq_len, _ = x.shape
        x = torch.split(x, self.heads * self.head_size, dim=-1)
        x = torch.stack(x, dim=-2)
        qw, kw = x[..., 0, :], x[..., 1, :]
        qw = qw.view(batch_size, seq_len, self.heads, self.head_size)
        kw = kw.view(batch_size, seq_len, self.heads, self.head_size)

        if self.use_rope:
            pos_emb = self.rotary(inputs)
            cos_pos = torch.cos(pos_emb).repeat_interleave(2, dim=-1).unsqueeze(2)
            sin_pos = torch.sin(pos_emb).repeat_interleave(2, dim=-1).unsqueeze(2)
            qw2 = qw * cos_pos + rotate_half(qw) * sin_pos
            kw2 = kw * cos_pos + rotate_half(kw) * sin_pos
            logits = torch.einsum('bmhd,bnhd->bhmn', qw2, kw2)
        else:
            logits = torch.einsum('bmhd,bnhd->bhmn', qw, kw)

        logits = logits / (self.head_size ** 0.5)

        tri_mask = torch.triu(torch.ones(seq_len, seq_len, device=logits.device), diagonal=0)
        logits = logits - (1 - tri_mask.unsqueeze(0).unsqueeze(0)) * 1e12

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
            combined_mask = torch.matmul(mask.transpose(-1, -2).float(), mask.float())
            logits = logits - (1 - combined_mask) * 1e12

        return logits


def multilabel_categorical_crossentropy(y_pred, y_true):
    y_pred = y_pred.view(y_pred.shape[0], -1)
    y_true = y_true.view(y_true.shape[0], -1)
    y_pred = (1 - 2 * y_true) * y_pred
    y_pred_neg = y_pred - y_true * 1e12
    y_pred_pos = y_pred - (1 - y_true) * 1e12
    zeros = torch.zeros_like(y_pred[..., :1])
    y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
    y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
    neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
    pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
    return neg_loss + pos_loss


# ===================== 俚语工具 =====================
def load_slang_lexicon(cfg: Config):
    global SLANG_LEXICON
    if SLANG_LEXICON is not None:
        return SLANG_LEXICON
    path = getattr(cfg, "slang_lex_path", "dataset/hate/annotated_lexicon.json")
    if not os.path.exists(path):
        SLANG_LEXICON = []
        return SLANG_LEXICON
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    entries = []
    for it in j.get("terms", []):
        term = _s(it.get("term", "")).strip()
        if not term:
            continue
        cat = norm_group_6(_s(it.get("category", "")).strip())
        definition = _s(it.get("definition", "")).strip()
        entries.append({"term": term, "group": cat, "definition": definition})
        try:
            jieba.add_word(term)
        except Exception:
            pass
    SLANG_LEXICON = entries
    return SLANG_LEXICON


def _find_slang(phrase, role, lex, max_hits=3):
    hits = []
    tokens = set(jieba.lcut(phrase))
    for e in lex:
        if e["term"] in tokens:
            hits.append({
                "term": e["term"],
                "role": role,
                "group": e["group"],
                "definition": e["definition"]
            })
            if len(hits) >= max_hits:
                break
    return hits


def build_slang_seg_pair(t, a, cfg):
    """Stage-HG 用：基于 T/A 构造 [S] 段。B1 会整体禁用 cfg.S2_use_slang。"""
    if not getattr(cfg, "S2_use_slang", True):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(t, "T", lex) + _find_slang(a, "A", lex)
    if not hits:
        return ""
    uniq, seen = [], set()
    for h in hits:
        k = (h["term"], h["role"], h["group"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(h)
    uniq = uniq[:getattr(cfg, "max_slang_hits_per_pair", 6)]
    segs = []
    for h in uniq:
        d = h["definition"][:getattr(cfg, "max_slang_def_len", 64)]
        segs.append(f"{MARK_SL}{h['term']}|{h['role']}|{h['group']}|{d}{MARK_SR}")
    return " ".join(segs)


def build_slang_seg_T(text, cfg):
    if not getattr(cfg, "T_use_slang", False):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(text, "T", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6))
    if not hits:
        return ""
    segs = []
    seen = set()
    for h in hits:
        k = (h["term"], h["role"], h["group"])
        if k in seen:
            continue
        seen.add(k)
        d = h["definition"][:getattr(cfg, "max_slang_def_len", 64)]
        segs.append(f"{MARK_SL}{h['term']}|{h['role']}|{h['group']}|{d}{MARK_SR}")
    return " ".join(segs)


def build_slang_seg_A(text, t, cfg):
    if not getattr(cfg, "A_use_slang", False):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(t, "T", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6)) + \
           _find_slang(text, "A", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6))
    if not hits:
        return ""
    segs = []
    seen = set()
    for h in hits:
        k = (h["term"], h["role"], h["group"])
        if k in seen:
            continue
        seen.add(k)
        d = h["definition"][:getattr(cfg, "max_slang_def_len", 64)]
        segs.append(f"{MARK_SL}{h['term']}|{h['role']}|{h['group']}|{d}{MARK_SR}")
    return " ".join(segs)

def build_slang_seg_A_uncond(text, cfg):
    """用于 C3：Stage-A 无条件抽取时的俚语注入，只依赖文本本身。"""
    if not getattr(cfg, "A_use_slang", False):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(text, "A", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6))
    if not hits:
        return ""
    segs = []
    seen = set()
    for h in hits:
        k = (h["term"], h["role"], h["group"])
        if k in seen:
            continue
        seen.add(k)
        d = h["definition"][:getattr(cfg, "max_slang_def_len", 64)]
        segs.append(f"{MARK_SL}{h['term']}|{h['role']}|{h['group']}|{d}{MARK_SR}")
    return " ".join(segs)



def build_slang_subset(cfg: Config, data_path: str):
    """动态构建 slang 子集：content 命中任一俚语词项则入子集（与是否注入无关）。"""
    load_slang_lexicon(cfg)
    lex = SLANG_LEXICON or []
    if not lex:
        print("[SlangSubset] WARNING: slang lexicon is empty, subset will be empty.")
        return []
    data = load_json_array(data_path)
    subset = []
    for item in data:
        text = _s(item.get("content", "")).strip()
        hits = _find_slang(text, "T", lex, max_hits=1)
        if hits:
            subset.append(item)
    print(f"[SlangSubset] From {len(data)} samples, selected {len(subset)} with slang.")
    return subset


# ===================== Marker helpers =====================
def insert_T_mark(text, t_span):
    s, e, _ = t_span
    return text[:s] + MARK_TL + text[s:e] + MARK_TR + text[e:]


def insert_A_mark(marked_text, a_txt):
    pa = marked_text.find(a_txt)
    if pa < 0:
        return marked_text
    return marked_text[:pa] + MARK_AL + a_txt + MARK_AR + marked_text[pa + len(a_txt):]


def _add_T_tokens(tok, enc):
    add = {"additional_special_tokens": ["[T]", "[/T]"]}
    tok.add_special_tokens(add)
    enc.resize_token_embeddings(len(tok))


def _add_TAS_tokens(tok, enc):
    add = {"additional_special_tokens": ["[T]", "[/T]", "[A]", "[/A]", "[S]", "[/S]"]}
    tok.add_special_tokens(add)
    enc.resize_token_embeddings(len(tok))


# ===================== Stage-T =====================
class DS_T_GP(Dataset):
    """Stage-T：输入 (query_T(+slang), text)，在第二句 text 上标注所有 Target spans。"""

    def __init__(self, data, tok, max_len, cfg: Config):
        self.samples = []
        self.tok = tok
        self.max_len = max_len
        self.cfg = cfg

        for item in data:
            text = _s(item.get("content", "")).strip()
            quads = build_gold_quads(item)

            slang_seg = build_slang_seg_T(text, cfg)
            query = T_QUERY_DEFAULT + (" " + slang_seg if slang_seg else "")

            enc = self.tok(
                query,
                text,
                max_length=self.max_len,
                truncation=True,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt"
            )
            ids = enc["input_ids"].squeeze(0)
            att = enc["attention_mask"].squeeze(0)
            seq_ids = enc.sequence_ids()

            gp_mask = torch.zeros_like(ids)
            for i, sid in enumerate(seq_ids):
                if sid == 1 and att[i] == 1:
                    gp_mask[i] = 1

            gold_spans = []
            for (t, _, _, _) in quads:
                if t == "NULL":
                    continue
                start_search = 0
                while True:
                    posT = text.find(t, start_search)
                    if posT < 0:
                        break
                    endT = posT + len(t)
                    st_tok = enc.char_to_token(0, posT, sequence_index=1)
                    ed_tok = enc.char_to_token(0, endT - 1, sequence_index=1)
                    if st_tok is not None and ed_tok is not None:
                        gold_spans.append((st_tok, ed_tok))
                    start_search = posT + 1

            gold_spans = list(set(gold_spans))

            self.samples.append({
                "input_ids": ids,
                "attention_mask": att,
                "gp_mask": gp_mask,
                "gold_spans": gold_spans,
                "text": text
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_T_GP(batch):
    out = {}
    for k in ["input_ids", "attention_mask", "gp_mask"]:
        out[k] = torch.stack([x[k] for x in batch], 0)

    batch_size = len(batch)
    seq_len = batch[0]["input_ids"].shape[0]
    labels = torch.zeros((batch_size, 1, seq_len, seq_len))

    for idx, x in enumerate(batch):
        for (s, e) in x["gold_spans"]:
            if s < seq_len and e < seq_len:
                labels[idx, 0, s, e] = 1.0

    out["labels"] = labels
    out["text"] = [x["text"] for x in batch]
    return out


class S1TModel_GP(nn.Module):
    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.T_dropout)
        self.gp = GlobalPointer(d, heads=1, head_size=cfg.T_gp_head_size, use_rope=cfg.T_gp_RoPE)

    def forward(self, input_ids, attention_mask, gp_mask=None, labels=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        H = self.drop(out.last_hidden_state)
        logits = self.gp(H, mask=gp_mask)
        loss = None
        if labels is not None:
            loss = multilabel_categorical_crossentropy(logits, labels).mean()
        return {"loss": loss, "logits": logits}


# ===================== Stage-A =====================
class DS_A_GP(Dataset):
    """Stage-A：输入 (query_A(t)(+slang), marked_text)，在第二句上标注 Argument spans。"""

    def __init__(self, data, tok, max_len, cfg: Config):
        self.samples = []
        self.tok = tok
        self.max_len = max_len
        self.cfg = cfg

        for item in data:
            text = _s(item.get("content", "")).strip()
            quads = build_gold_quads(item)

            # C3: Stage-A 无条件抽取 (P(A|X))：每条样本只编码一次，不插入 [T]，query 不包含目标
            if not getattr(cfg, "A_conditioned", True):
                slang_seg = build_slang_seg_A_uncond(text, cfg)
                query = A_QUERY_DEFAULT + (" " + slang_seg if slang_seg else "")
                marked_text = text

                enc = self.tok(
                    query,
                    marked_text,
                    max_length=self.max_len,
                    truncation=True,
                    padding="max_length",
                    return_offsets_mapping=True,
                    return_tensors="pt"
                )
                ids = enc["input_ids"].squeeze(0)
                att = enc["attention_mask"].squeeze(0)
                seq_ids = enc.sequence_ids()

                gp_mask = torch.zeros_like(ids)
                for i, sid in enumerate(seq_ids):
                    if sid == 1 and att[i] == 1:
                        gp_mask[i] = 1

                gold_spans = []
                for (_, a, _, _) in quads:
                    if a == "NULL" or not a:
                        continue
                    start_search = 0
                    while True:
                        posA = text.find(a, start_search)
                        if posA < 0:
                            break
                        endA = posA + len(a)
                        st_tok = enc.char_to_token(0, posA, sequence_index=1)
                        ed_tok = enc.char_to_token(0, endA - 1, sequence_index=1)
                        if st_tok is not None and ed_tok is not None:
                            gold_spans.append((st_tok, ed_tok))
                        start_search = posA + 1

                gold_spans = list(set(gold_spans))
                self.samples.append({
                    "input_ids": ids,
                    "attention_mask": att,
                    "gp_mask": gp_mask,
                    "gold_spans": gold_spans,
                    "orig_text": text,
                    "t_text": "",
                })
                continue

            # 主实验：Stage-A 条件化抽取 (P(A|T,X))：按 target 逐个构造样本
            for (t, a, _, _) in quads:
                if t == "NULL":
                    continue
                posT = text.find(t)
                if posT < 0:
                    continue
                t_span = (posT, posT + len(t), t)
                marked_text = insert_T_mark(text, t_span)

                slang_seg = build_slang_seg_A(text, t, cfg)
                query = f"找出针对{t}的攻击观点" + (" " + slang_seg if slang_seg else "")

                enc = self.tok(
                    query,
                    marked_text,
                    max_length=self.max_len,
                    truncation=True,
                    padding="max_length",
                    return_offsets_mapping=True,
                    return_tensors="pt"
                )
                ids = enc["input_ids"].squeeze(0)
                att = enc["attention_mask"].squeeze(0)
                seq_ids = enc.sequence_ids()

                gp_mask = torch.zeros_like(ids)
                for i, sid in enumerate(seq_ids):
                    if sid == 1 and att[i] == 1:
                        gp_mask[i] = 1

                gold_spans = []
                if a != "NULL" and len(a) > 0:
                    posA = marked_text.find(a)
                    if posA >= 0:
                        endA = posA + len(a)
                        st_tok = enc.char_to_token(0, posA, sequence_index=1)
                        ed_tok = enc.char_to_token(0, endA - 1, sequence_index=1)
                        if st_tok is not None and ed_tok is not None:
                            gold_spans.append((st_tok, ed_tok))

                self.samples.append({
                    "input_ids": ids,
                    "attention_mask": att,
                    "gp_mask": gp_mask,
                    "gold_spans": gold_spans,
                    "orig_text": text,
                    "t_text": t,
                })


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_A_GP(batch):
    out = {}
    for k in ["input_ids", "attention_mask", "gp_mask"]:
        out[k] = torch.stack([x[k] for x in batch], 0)

    batch_size = len(batch)
    seq_len = batch[0]["input_ids"].shape[0]
    labels = torch.zeros((batch_size, 1, seq_len, seq_len))
    for idx, x in enumerate(batch):
        for (s, e) in x["gold_spans"]:
            if s < seq_len and e < seq_len:
                labels[idx, 0, s, e] = 1.0
    out["labels"] = labels
    out["t_text"] = [x["t_text"] for x in batch]
    out["orig_text"] = [x["orig_text"] for x in batch]
    return out


class S1AModel_GP(nn.Module):
    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.A_dropout)
        self.gp = GlobalPointer(d, heads=1, head_size=cfg.A_gp_head_size, use_rope=cfg.A_gp_RoPE)

    def forward(self, input_ids, attention_mask, gp_mask=None, labels=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        H = self.drop(out.last_hidden_state)
        logits = self.gp(H, mask=gp_mask)
        loss = None
        if labels is not None:
            loss = multilabel_categorical_crossentropy(logits, labels).mean()
        return {"loss": loss, "logits": logits}


# ===================== Stage-HG (S2) =====================
class S2Model(nn.Module):
    """Stage-HG：pair-aware 多标签分类头（无 RoPE / 无 FGM；可消融俚语注入）。"""

    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.S2_dropout)
        self.fc_pair = nn.Linear(d * 5, d)
        self.fc_out = nn.Linear(d, len(GROUP_LABELS6))

    def forward(self, input_ids, attention_mask, seg_mask=None, t_mask=None, a_mask=None, group6=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        H = self.drop(out.last_hidden_state)  # [B,L,d]

        ctx_mask = (seg_mask if seg_mask is not None else attention_mask).float().unsqueeze(-1)
        ctx_vec = (H * ctx_mask).sum(dim=1) / (ctx_mask.sum(dim=1) + 1e-8)

        def masked_pool(mask):
            m = mask.float().unsqueeze(-1)
            numer = (H * m).sum(dim=1)
            denom = m.sum(dim=1)
            pooled = numer / (denom + 1e-8)
            pooled = torch.where(denom > 0, pooled, ctx_vec)
            return pooled

        t_vec = masked_pool(t_mask)
        a_vec = masked_pool(a_mask)

        pair_vec = torch.cat([t_vec, a_vec, ctx_vec, torch.abs(t_vec - a_vec), t_vec * a_vec], dim=-1)
        h = F.relu(self.fc_pair(pair_vec))
        h = self.drop(h)
        g = self.fc_out(h)

        loss = None
        if group6 is not None:
            loss = F.binary_cross_entropy_with_logits(g, group6)
        return {"loss": loss, "logits": g}


class DS_S2(Dataset):
    def __init__(self, triples, tok, max_len, cfg: Config):
        self.data = triples
        self.tok = tok
        self.max_len = max_len
        self.cfg = cfg

        self.id_TL = tok.convert_tokens_to_ids(MARK_TL)
        self.id_TR = tok.convert_tokens_to_ids(MARK_TR)
        self.id_AL = tok.convert_tokens_to_ids(MARK_AL)
        self.id_AR = tok.convert_tokens_to_ids(MARK_AR)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        text_marked = x["text_marked"]
        query = S2_QUERY_DEFAULT

        enc = self.tok(
            query,
            text_marked,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        seq_ids = enc.sequence_ids()

        seg_mask = torch.zeros_like(input_ids)
        t_mask = torch.zeros_like(input_ids)
        a_mask = torch.zeros_like(input_ids)

        in_T = False
        in_A = False
        for i, sid in enumerate(seq_ids):
            if attention_mask[i] == 0:
                continue
            if sid == 1:
                seg_mask[i] = 1
                tid = input_ids[i].item()
                if tid == self.id_TL:
                    in_T = True
                    continue
                if tid == self.id_TR:
                    in_T = False
                    continue
                if tid == self.id_AL:
                    in_A = True
                    continue
                if tid == self.id_AR:
                    in_A = False
                    continue
                if in_T:
                    t_mask[i] = 1
                if in_A:
                    a_mask[i] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "seg_mask": seg_mask,
            "t_mask": t_mask,
            "a_mask": a_mask,
            "group6": torch.tensor(x["group6"], dtype=torch.float32),
        }


def collate_s2(batch):
    out = {}
    for k in ["input_ids", "attention_mask", "seg_mask", "t_mask", "a_mask", "group6"]:
        out[k] = torch.stack([x[k] for x in batch], 0)
    return out


def _build_s2_triples(cfg: Config):
    data = load_json_array(cfg.train_path)
    triples = []
    for item in tqdm(data, desc=f"Build S2 triples ({cfg.setting})"):
        text = _s(item.get("content", "")).strip()
        quads = build_gold_quads(item)
        for (t, a, h, g) in quads:
            if t == "NULL":
                continue
            posT = text.find(t)
            if posT < 0:
                continue

            marked = insert_T_mark(text, (posT, posT + len(t), t))
            if a != "NULL" and len(a) > 0:
                marked = insert_A_mark(marked, a)

            slang = build_slang_seg_pair(t, a, cfg)
            txt = marked + (" " + slang if slang else "")

            gvec = np.zeros(len(GROUP_LABELS6), dtype=np.float32)
            if h == "non-hate":
                gvec[GROUP2ID6["non-hate"]] = 1.0
            else:
                gs = [x for x in g.split("|") if x and x != "non-hate"]
                if not gs:
                    gs = ["Others"]
                for name in gs:
                    name = norm_group_6(name)
                    if name != "non-hate" and name in GROUP2ID6:
                        gvec[GROUP2ID6[name]] = 1.0

            triples.append({"text_marked": txt, "group6": gvec.tolist()})

    path = os.path.join(cfg.workdir, "s2_triples.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for x in triples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return path


# ===================== Threshold loading (per workdir) =====================
def _load_thr(cfg: Config):
    p = os.path.join(cfg.workdir, "thresholds.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
            cfg.thr_group6.update({k: float(v) for k, v in d.items() if k in GROUP_LABELS6})
            print("[Thr] loaded:", cfg.thr_group6)
        except Exception:
            pass


def _load_gp_thresholds(cfg: Config):
    p = os.path.join(cfg.workdir, "gp_thresholds.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
            if "T_gp_threshold" in d:
                cfg.T_gp_threshold = float(d["T_gp_threshold"])
            if "A_gp_threshold" in d:
                cfg.A_gp_threshold = float(d["A_gp_threshold"])
            print(f"[GP Thr] loaded: T={cfg.T_gp_threshold}, A={cfg.A_gp_threshold}")
        except Exception:
            pass


# ===================== Decoding helpers =====================
def _decode_T(cfg: Config, modelT, tokT, text: str):
    slang_seg = build_slang_seg_T(text, cfg)
    query = T_QUERY_DEFAULT + (" " + slang_seg if slang_seg else "")
    enc = tokT(
        query,
        text,
        max_length=cfg.T_max_length,
        truncation=True,
        padding="max_length",
        return_offsets_mapping=True,
        return_tensors="pt"
    )
    ids = enc["input_ids"].to(cfg.device)
    att = enc["attention_mask"].to(cfg.device)
    seq_ids = enc.sequence_ids()

    gp_mask = torch.zeros_like(ids)
    for i, sid in enumerate(seq_ids):
        if sid == 1 and att[0, i] == 1:
            gp_mask[0, i] = 1

    with torch.no_grad():
        out = modelT(ids, att, gp_mask=gp_mask)
        logits = out["logits"][0, 0]

    threshold = getattr(cfg, "T_gp_threshold", 0.0)
    pos_indices = torch.nonzero(logits > threshold).cpu().numpy()

    offsets = enc["offset_mapping"][0]
    spans = []
    for (s, e) in pos_indices:
        if s >= len(offsets) or e >= len(offsets):
            continue
        os_, _ = offsets[s]
        _, oe_ = offsets[e]
        if os_.item() == 0 and oe_.item() == 0:
            continue
        st = os_.item()
        ed = oe_.item()
        frag = text[st:ed]
        spans.append((st, ed, frag, logits[s, e].item()))

    best = {}
    for st, ed, frag, sc in spans:
        k = (st, ed, frag)
        if (k not in best) or (sc > best[k]):
            best[k] = sc
    spans = [(st, ed, frag, best[(st, ed, frag)]) for (st, ed, frag) in best]
    spans.sort(key=lambda x: x[3], reverse=True)
    return [(st, ed, frag) for st, ed, frag, _ in spans]


def _decode_A_for_T(cfg: Config, modelA, tokA, text: str, t_span):
    marked = insert_T_mark(text, t_span)
    t_txt = t_span[2]

    slang_seg = build_slang_seg_A(text, t_txt, cfg)
    query = f"找出针对{t_txt}的攻击观点" + (" " + slang_seg if slang_seg else "")

    enc = tokA(
        query,
        marked,
        max_length=cfg.A_max_length,
        truncation=True,
        padding="max_length",
        return_offsets_mapping=True,
        return_tensors="pt"
    )
    ids = enc["input_ids"].to(cfg.device)
    att = enc["attention_mask"].to(cfg.device)
    seq_ids = enc.sequence_ids()

    gp_mask = torch.zeros_like(ids)
    for i, sid in enumerate(seq_ids):
        if sid == 1 and att[0, i] == 1:
            gp_mask[0, i] = 1

    with torch.no_grad():
        out = modelA(ids, att, gp_mask=gp_mask)
        logits = out["logits"][0, 0]

    threshold = getattr(cfg, "A_gp_threshold", 0.0)
    pos_indices = torch.nonzero(logits > threshold).cpu().numpy()
    offsets = enc["offset_mapping"][0]

    spans = []
    for (s, e) in pos_indices:
        if s >= len(offsets) or e >= len(offsets):
            continue
        os_, _ = offsets[s]
        _, oe_ = offsets[e]
        if os_.item() == 0 and oe_.item() == 0:
            continue
        frag = marked[os_.item():oe_.item()]
        spans.append((os_.item(), oe_.item(), frag, logits[s, e].item()))

    spans.sort(key=lambda x: x[3], reverse=True)
    spans = spans[:cfg.perT_topk_A]
    return [(s, e, f) for s, e, f, _ in spans], marked


# ===================== Training loops =====================
def _train_gp_span(cfg: Config, model, tok, ds_cls, collate_fn, max_len, bsz, epochs, lr, warmup, wd, grad_clip, use_fgm, fgm_eps, save_path):
    set_seed(cfg.seed)
    data = load_json_array(cfg.train_path)
    ds = ds_cls(data, tok, max_len, cfg)
    dl = DataLoader(ds, batch_size=bsz, shuffle=True, collate_fn=collate_fn)

    model.train()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(total_steps * warmup), num_training_steps=total_steps)

    fgm = FGM(model) if use_fgm else None

    for ep in range(1, epochs + 1):
        losses = []
        for batch in tqdm(dl, desc=f"Train {os.path.basename(save_path)} ep{ep}"):
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(cfg.device)

            out = model(batch["input_ids"], batch["attention_mask"], gp_mask=batch["gp_mask"], labels=batch["labels"])
            loss = out["loss"]
            opt.zero_grad()
            loss.backward()

            if fgm is not None:
                fgm.attack(epsilon=fgm_eps)
                out_adv = model(batch["input_ids"], batch["attention_mask"], gp_mask=batch["gp_mask"], labels=batch["labels"])
                out_adv["loss"].backward()
                fgm.restore()

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()

            losses.append(loss.item())

        print(f"[Train] {os.path.basename(save_path)} epoch={ep} avg_loss={float(np.mean(losses)):.6f}")

    torch.save(model.state_dict(), save_path)
    print(f"[Saved] {save_path}")

def _decode_A_uncond(cfg: Config, modelA, tokA, text: str):
    """C3: Stage-A 无条件抽取：P(A|X)。返回 (A_spans, marked_text)。"""
    slang_seg = build_slang_seg_A_uncond(text, cfg)
    query = A_QUERY_DEFAULT + (" " + slang_seg if slang_seg else "")
    marked = text

    enc = tokA(
        query,
        marked,
        max_length=cfg.A_max_length,
        truncation=True,
        padding="max_length",
        return_offsets_mapping=True,
        return_tensors="pt"
    )
    ids = enc["input_ids"].to(cfg.device)
    att = enc["attention_mask"].to(cfg.device)
    seq_ids = enc.sequence_ids()

    gp_mask = torch.zeros_like(ids)
    for i, sid in enumerate(seq_ids):
        if sid == 1 and att[0, i] == 1:
            gp_mask[0, i] = 1

    with torch.no_grad():
        out = modelA(ids, att, gp_mask=gp_mask)
        logits = out["logits"][0, 0]

    threshold = getattr(cfg, "A_gp_threshold", 0.0)
    pos_indices = torch.nonzero(logits > threshold).cpu().numpy()
    offsets = enc["offset_mapping"][0]

    spans = []
    for (s, e) in pos_indices:
        if s >= len(offsets) or e >= len(offsets):
            continue
        os_, _ = offsets[s]
        _, oe_ = offsets[e]
        if os_.item() == 0 and oe_.item() == 0:
            continue
        frag = marked[os_.item():oe_.item()].strip()
        if not frag:
            continue
        spans.append((os_.item(), oe_.item(), frag, logits[s, e].item()))

    best = {}
    for st, ed, frag, sc in spans:
        k = (st, ed, frag)
        if (k not in best) or (sc > best[k]):
            best[k] = sc
    spans = [(st, ed, frag, best[(st, ed, frag)]) for (st, ed, frag) in best]
    spans.sort(key=lambda x: x[3], reverse=True)

    return [(st, ed, frag) for st, ed, frag, _ in spans], marked


def _heuristic_pair_TA(pT_spans, pA_spans, topk: int):
    """C3: 为每个 T 选择 top-k 最近的 A（按 span 中心点距离）。"""
    if not pT_spans or not pA_spans:
        return []
    out = []
    a_centers = [((a[0] + a[1]) / 2.0) for a in pA_spans]
    for t in pT_spans:
        tc = (t[0] + t[1]) / 2.0
        dist = sorted([(abs(tc - a_centers[i]), i) for i in range(len(pA_spans))], key=lambda x: x[0])
        for _, ai in dist[:max(1, topk)]:
            out.append((t, pA_spans[ai]))
    return out



def _train_s2(cfg: Config, model2, tok2, save_path):
    set_seed(cfg.seed)
    triples_path = _build_s2_triples(cfg)
    triples = [json.loads(x) for x in open(triples_path, "r", encoding="utf-8") if x.strip()]

    ds = DS_S2(triples, tok2, cfg.S2_max_length, cfg)
    dl = DataLoader(ds, batch_size=cfg.S2_bsz, shuffle=True, collate_fn=collate_s2)

    model2.train()
    opt = AdamW(model2.parameters(), lr=cfg.S2_lr, weight_decay=cfg.S2_wd)
    total_steps = cfg.S2_epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(total_steps * cfg.S2_warmup), num_training_steps=total_steps)

    for ep in range(1, cfg.S2_epochs + 1):
        losses = []
        for batch in tqdm(dl, desc=f"Train stageHG ep{ep}"):
            for k in batch:
                batch[k] = batch[k].to(cfg.device)
            out = model2(
                batch["input_ids"],
                batch["attention_mask"],
                seg_mask=batch["seg_mask"],
                t_mask=batch["t_mask"],
                a_mask=batch["a_mask"],
                group6=batch["group6"],
            )
            loss = out["loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model2.parameters(), cfg.S2_grad_clip)
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f"[Train] stageHG epoch={ep} avg_loss={float(np.mean(losses)):.6f}")

    torch.save(model2.state_dict(), save_path)
    print(f"[Saved] {save_path}")


# ===================== Evaluation (Hard + Soft) =====================
def _eval_full_core(cfg: Config, modelT, tokT, modelA, tokA, model2, tok2, dataset, data_name="dataset", calc_soft=True):
    load_slang_lexicon(cfg)

    cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    gold_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    pred_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    em = 0
    tot = 0

    if calc_soft:
        soft_gold = {k: [] for k in ["T", "A", "TA", "TAH", "Q"]}
        soft_pred = {k: [] for k in ["T", "A", "TA", "TAH", "Q"]}

    with torch.no_grad():
        for item in dataset:
            tot += 1
            text = _s(item.get("content", "")).strip()
            gquads = build_gold_quads(item)

            gT = set([t for t, _, _, _ in gquads if t != "NULL"])
            gA = set([a for _, a, _, _ in gquads if a != "NULL"])
            gTA = set([(t, a) for t, a, _, _ in gquads if t != "NULL" and a != "NULL"])
            gTAH = set()
            gQ = set()
            for t, a, h, g in gquads:
                if t == "NULL" or a == "NULL":
                    continue
                if h == "non-hate":
                    gQ.add((t, a, h, "non-hate"))
                    gTAH.add((t, a, h))
                else:
                    for gg in [x for x in g.split("|") if x != "non-hate"]:
                        gQ.add((t, a, h, gg))
                        gTAH.add((t, a, h))

            pQ = set()
            pTAH = set()
            pTA = set()
            pA_set = set()
            pT_set = set()

            pT_spans = _decode_T(cfg, modelT, tokT, text)
            pT_set = set([s[2] for s in pT_spans if s[2].strip()])

            if getattr(cfg, "A_conditioned", True):
                for tsp in pT_spans:
                    t_txt = tsp[2]
                    Asp, markedT = _decode_A_for_T(cfg, modelA, tokA, text, tsp)
                    for asp in Asp:
                        a_txt = asp[2]
                        if not a_txt.strip():
                            continue
                        pA_set.add(a_txt)
                        pTA.add((t_txt, a_txt))

                        markedTA = insert_A_mark(markedT, a_txt)
                        slang = build_slang_seg_pair(t_txt, a_txt, cfg)
                        s2in = markedTA + (" " + slang if slang else "")

                        enc2 = tok2(S2_QUERY_DEFAULT, s2in, max_length=cfg.S2_max_length, truncation=True, padding="max_length", return_tensors="pt")
                        ids2 = enc2["input_ids"].to(cfg.device)
                        att2 = enc2["attention_mask"].to(cfg.device)
                        seq_ids = enc2.sequence_ids()

                        seg_mask = torch.zeros_like(ids2)
                        t_mask = torch.zeros_like(ids2)
                        a_mask = torch.zeros_like(ids2)

                        id_TL = tok2.convert_tokens_to_ids(MARK_TL)
                        id_TR = tok2.convert_tokens_to_ids(MARK_TR)
                        id_AL = tok2.convert_tokens_to_ids(MARK_AL)
                        id_AR = tok2.convert_tokens_to_ids(MARK_AR)
                        in_T = False
                        in_A = False
                        for ii, sid in enumerate(seq_ids):
                            if att2[0, ii] == 0:
                                continue
                            if sid == 1:
                                seg_mask[0, ii] = 1
                                tid = ids2[0, ii].item()
                                if tid == id_TL:
                                    in_T = True
                                    continue
                                if tid == id_TR:
                                    in_T = False
                                    continue
                                if tid == id_AL:
                                    in_A = True
                                    continue
                                if tid == id_AR:
                                    in_A = False
                                    continue
                                if in_T:
                                    t_mask[0, ii] = 1
                                if in_A:
                                    a_mask[0, ii] = 1

                        out2 = model2(ids2, att2, seg_mask=seg_mask, t_mask=t_mask, a_mask=a_mask)
                        prob = torch.sigmoid(out2["logits"][0]).detach().cpu().numpy()

                        pred_groups = []
                        for gi, p in enumerate(prob):
                            lab = GROUP_LABELS6[gi]
                            thr = cfg.thr_group6.get(lab, 0.5)
                            if p >= thr:
                                pred_groups.append(lab)
                        if not pred_groups:
                            pred_groups = ["non-hate"]

                        h_pred = "non-hate" if pred_groups == ["non-hate"] else "hate"
                        pTAH.add((t_txt, a_txt, h_pred))
                        if h_pred == "non-hate":
                            pQ.add((t_txt, a_txt, "non-hate", "non-hate"))
                        else:
                            for gg in [x for x in pred_groups if x != "non-hate"]:
                                pQ.add((t_txt, a_txt, "hate", gg))
            else:
                pA_spans, _ = _decode_A_uncond(cfg, modelA, tokA, text)
                pairs = _heuristic_pair_TA(pT_spans, pA_spans, topk=getattr(cfg, "C3_pair_topk", 2))

                for tsp, asp in pairs:
                    t_txt = tsp[2]
                    a_txt = asp[2]
                    if (not t_txt.strip()) or (not a_txt.strip()):
                        continue
                    pA_set.add(a_txt)
                    pTA.add((t_txt, a_txt))

                    markedT = insert_T_mark(text, tsp)
                    markedTA = insert_A_mark(markedT, a_txt)
                    slang = build_slang_seg_pair(t_txt, a_txt, cfg)
                    s2in = markedTA + (" " + slang if slang else "")

                    enc2 = tok2(S2_QUERY_DEFAULT, s2in, max_length=cfg.S2_max_length, truncation=True, padding="max_length", return_tensors="pt")
                    ids2 = enc2["input_ids"].to(cfg.device)
                    att2 = enc2["attention_mask"].to(cfg.device)
                    seq_ids = enc2.sequence_ids()

                    seg_mask = torch.zeros_like(ids2)
                    t_mask = torch.zeros_like(ids2)
                    a_mask = torch.zeros_like(ids2)

                    id_TL = tok2.convert_tokens_to_ids(MARK_TL)
                    id_TR = tok2.convert_tokens_to_ids(MARK_TR)
                    id_AL = tok2.convert_tokens_to_ids(MARK_AL)
                    id_AR = tok2.convert_tokens_to_ids(MARK_AR)
                    in_T = False
                    in_A = False
                    for ii, sid in enumerate(seq_ids):
                        if att2[0, ii] == 0:
                            continue
                        if sid == 1:
                            seg_mask[0, ii] = 1
                            tid = ids2[0, ii].item()
                            if tid == id_TL:
                                in_T = True
                                continue
                            if tid == id_TR:
                                in_T = False
                                continue
                            if tid == id_AL:
                                in_A = True
                                continue
                            if tid == id_AR:
                                in_A = False
                                continue
                            if in_T:
                                t_mask[0, ii] = 1
                            if in_A:
                                a_mask[0, ii] = 1
                    out2 = model2(ids2, att2, seg_mask=seg_mask, t_mask=t_mask, a_mask=a_mask)
                    prob = torch.sigmoid(out2["logits"][0]).detach().cpu().numpy()

                    pred_groups = []
                    for gi, p in enumerate(prob):
                        lab = GROUP_LABELS6[gi]
                        thr = cfg.thr_group6.get(lab, 0.5)
                        if p >= thr:
                            pred_groups.append(lab)
                    if not pred_groups:
                        pred_groups = ["non-hate"]

                    h_pred = "non-hate" if pred_groups == ["non-hate"] else "hate"
                    pTAH.add((t_txt, a_txt, h_pred))
                    if h_pred == "non-hate":
                        pQ.add((t_txt, a_txt, "non-hate", "non-hate"))
                    else:
                        for gg in [x for x in pred_groups if x != "non-hate"]:
                            pQ.add((t_txt, a_txt, "hate", gg))

            gold_cnt["T"] += len(gT)
            pred_cnt["T"] += len(pT_set)
            cnt["T"] += len(gT & pT_set)
            gold_cnt["A"] += len(gA)
            pred_cnt["A"] += len(pA_set)
            cnt["A"] += len(gA & pA_set)
            gold_cnt["TA"] += len(gTA)
            pred_cnt["TA"] += len(pTA)
            cnt["TA"] += len(gTA & pTA)
            gold_cnt["TAH"] += len(gTAH)
            pred_cnt["TAH"] += len(pTAH)
            cnt["TAH"] += len(gTAH & pTAH)
            gold_cnt["Q"] += len(gQ)
            pred_cnt["Q"] += len(pQ)
            cnt["Q"] += len(gQ & pQ)
            if gQ == pQ:
                em += 1

            if calc_soft:
                soft_gold["T"].extend(list(gT)); soft_pred["T"].extend(list(pT_set))
                soft_gold["A"].extend(list(gA)); soft_pred["A"].extend(list(pA_set))
                soft_gold["TA"].extend(list(gTA)); soft_pred["TA"].extend(list(pTA))
                soft_gold["TAH"].extend(list(gTAH)); soft_pred["TAH"].extend(list(pTAH))
                soft_gold["Q"].extend(list(gQ)); soft_pred["Q"].extend(list(pQ))

    def get_f1(k):
        p = cnt[k] / (pred_cnt[k] + 1e-9)
        r = cnt[k] / (gold_cnt[k] + 1e-9)
        return p, r, 2 * p * r / (p + r + 1e-9)

    qt = get_f1("Q")
    print(f"\n[Eval on {data_name}] EM: {em / max(1, tot):.4f}")
    print(f"Target: P={get_f1('T')[0]:.4f} R={get_f1('T')[1]:.4f} F1={get_f1('T')[2]:.4f}")
    print(f"Argmt : P={get_f1('A')[0]:.4f} R={get_f1('A')[1]:.4f} F1={get_f1('A')[2]:.4f}")
    print(f"T-A   : P={get_f1('TA')[0]:.4f} R={get_f1('TA')[1]:.4f} F1={get_f1('TA')[2]:.4f}")
    print(f"T-A-H : P={get_f1('TAH')[0]:.4f} R={get_f1('TAH')[1]:.4f} F1={get_f1('TAH')[2]:.4f}")
    print(f"Quad  : P={qt[0]:.4f} R={qt[1]:.4f} F1={qt[2]:.4f}")

    if not calc_soft:
        return

    def _soft_span_match(a, b):
        a = (a or "").strip()
        b = (b or "").strip()
        if not a or not b:
            return False
        if a == b:
            return True
        return (a in b) or (b in a)

    def _count_soft(pred_items, gold_items, match_func):
        pred = list(pred_items)
        gold = list(gold_items)
        used = [False] * len(gold)
        tp = 0
        for p in pred:
            for j, g in enumerate(gold):
                if used[j]:
                    continue
                if match_func(p, g):
                    used[j] = True
                    tp += 1
                    break
        fp = len(pred) - tp
        fn = len(gold) - tp
        return tp, fp, fn

    t_tp, t_fp, t_fn = _count_soft(soft_pred["T"], soft_gold["T"], lambda p, g: _soft_span_match(p, g))
    a_tp, a_fp, a_fn = _count_soft(soft_pred["A"], soft_gold["A"], lambda p, g: _soft_span_match(p, g))

    def _match_ta(p, g):
        return _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    ta_tp, ta_fp, ta_fn = _count_soft(soft_pred["TA"], soft_gold["TA"], _match_ta)

    def _match_tah(p, g):
        return (p[2] == g[2]) and _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    tah_tp, tah_fp, tah_fn = _count_soft(soft_pred["TAH"], soft_gold["TAH"], _match_tah)

    def _match_quad(p, g):
        return (p[2] == g[2]) and (p[3] == g[3]) and _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    q_tp, q_fp, q_fn = _count_soft(soft_pred["Q"], soft_gold["Q"], _match_quad)

    soft_T = prf1(t_tp, t_fp, t_fn)
    soft_A = prf1(a_tp, a_fp, a_fn)
    soft_TA = prf1(ta_tp, ta_fp, ta_fn)
    soft_TAH = prf1(tah_tp, tah_fp, tah_fn)
    soft_Q = prf1(q_tp, q_fp, q_fn)

    print("\n[Soft Matching]")
    print(f"Target: P={soft_T[0]:.4f} R={soft_T[1]:.4f} F1={soft_T[2]:.4f}")
    print(f"Argmt : P={soft_A[0]:.4f} R={soft_A[1]:.4f} F1={soft_A[2]:.4f}")
    print(f"T-A   : P={soft_TA[0]:.4f} R={soft_TA[1]:.4f} F1={soft_TA[2]:.4f}")
    print(f"T-A-H : P={soft_TAH[0]:.4f} R={soft_TAH[1]:.4f} F1={soft_TAH[2]:.4f}")
    print(f"Quad  : P={soft_Q[0]:.4f} R={soft_Q[1]:.4f} F1={soft_Q[2]:.4f}")


def train(cfg: Config):
    os.makedirs(cfg.workdir, exist_ok=True)
    set_seed(cfg.seed)

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    mT = S1TModel_GP(encT, cfg).to(cfg.device)
    _train_gp_span(
        cfg, mT, tokT,
        ds_cls=DS_T_GP,
        collate_fn=collate_T_GP,
        max_len=cfg.T_max_length,
        bsz=cfg.T_bsz,
        epochs=cfg.T_epochs,
        lr=cfg.T_lr,
        warmup=cfg.T_warmup,
        wd=cfg.T_wd,
        grad_clip=cfg.T_grad_clip,
        use_fgm=cfg.T_use_fgm,
        fgm_eps=cfg.T_fgm_epsilon,
        save_path=os.path.join(cfg.workdir, "stageT.pt")
    )

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    mA = S1AModel_GP(encA, cfg).to(cfg.device)
    _train_gp_span(
        cfg, mA, tokA,
        ds_cls=DS_A_GP,
        collate_fn=collate_A_GP,
        max_len=cfg.A_max_length,
        bsz=cfg.A_bsz,
        epochs=cfg.A_epochs,
        lr=cfg.A_lr,
        warmup=cfg.A_warmup,
        wd=cfg.A_wd,
        grad_clip=cfg.A_grad_clip,
        use_fgm=cfg.A_use_fgm,
        fgm_eps=cfg.A_fgm_epsilon,
        save_path=os.path.join(cfg.workdir, "stageA.pt")
    )

    tok2 = AutoTokenizer.from_pretrained(cfg.model_path_s2)
    enc2 = AutoModel.from_pretrained(cfg.model_path_s2)
    _add_TAS_tokens(tok2, enc2)
    m2 = S2Model(enc2, cfg).to(cfg.device)
    _train_s2(cfg, m2, tok2, save_path=os.path.join(cfg.workdir, "stageHG.pt"))


def eval(cfg: Config):
    os.makedirs(cfg.workdir, exist_ok=True)
    _load_thr(cfg)
    _load_gp_thresholds(cfg)

    test = load_json_array(cfg.test_path)
    slang_test = build_slang_subset(cfg, cfg.test_path)

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    mT = S1TModel_GP(encT, cfg).to(cfg.device)
    pT = os.path.join(cfg.workdir, "stageT.pt")
    assert os.path.exists(pT), f"Missing {pT}"
    mT.load_state_dict(torch.load(pT, map_location=cfg.device))
    mT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    mA = S1AModel_GP(encA, cfg).to(cfg.device)
    pA = os.path.join(cfg.workdir, "stageA.pt")
    assert os.path.exists(pA), f"Missing {pA}"
    mA.load_state_dict(torch.load(pA, map_location=cfg.device))
    mA.eval()

    tok2 = AutoTokenizer.from_pretrained(cfg.model_path_s2)
    enc2 = AutoModel.from_pretrained(cfg.model_path_s2)
    _add_TAS_tokens(tok2, enc2)
    m2 = S2Model(enc2, cfg).to(cfg.device)
    p2 = os.path.join(cfg.workdir, "stageHG.pt")
    assert os.path.exists(p2), f"Missing {p2}"
    m2.load_state_dict(torch.load(p2, map_location=cfg.device))
    m2.eval()

    _eval_full_core(cfg, mT, tokT, mA, tokA, m2, tok2, test, data_name="test_fixed", calc_soft=True)
    if slang_test:
        _eval_full_core(cfg, mT, tokT, mA, tokA, m2, tok2, slang_test, data_name="test_fixed_slang_subset", calc_soft=True)


def build_cfg(setting: str) -> Config:
    cfg = Config()
    cfg.setting = setting
    cfg.workdir = os.path.join("runs", "ablations", "C", setting)
    os.makedirs(cfg.workdir, exist_ok=True)

    # 固定：C组不动 query/markers（保持与主实验一致）
    cfg.use_query = True
    cfg.use_markers = True

    # defaults（与主实验一致）
    cfg.T_use_slang = True
    cfg.A_use_slang = True
    cfg.S2_use_slang = True
    cfg.T_gp_RoPE = True
    cfg.A_gp_RoPE = True
    cfg.T_use_fgm = True
    cfg.A_use_fgm = True

    if setting == "C3":
        # C3: Unconditioned Stage-A + Heuristic Pairing
        cfg.A_conditioned = False
        cfg.C3_pair_topk = 2
        # 其余保持主实验（SPCD/query/markers/slang/RoPE/FGM 等均不改；其中 RoPE/FGM 仅适用于 T/A）
    else:
        raise ValueError(f"Unknown setting: {setting}")

    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["C3"])
    ap.add_argument("--mode", required=True, choices=["train", "eval"])
    args = ap.parse_args()

    cfg = build_cfg(args.setting)
    print(f"[Ablation-C] setting={cfg.setting} workdir={cfg.workdir}")
    print(f"  slang(T/A/HG)={(cfg.T_use_slang, cfg.A_use_slang, cfg.S2_use_slang)}  rope(T/A)={(cfg.T_gp_RoPE, cfg.A_gp_RoPE)}  fgm(T/A)={(cfg.T_use_fgm, cfg.A_use_fgm)}")

    if args.mode == "train":
        train(cfg)
    else:
        eval(cfg)


if __name__ == "__main__":
    main()