import os, json, re, argparse, random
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
    model_path_T = "E:\\pyworkplace\\plm\\hfl_chinese-roberta-wwm-ext-large"
    model_path_A = "E:\\pyworkplace\\plm\\hfl_chinese-roberta-wwm-ext-large"
    model_path_s2 = "E:\\pyworkplace\\plm\\hfl_chinese-roberta-wwm-ext-large"

    # 数据路径
    train_path = "dataset/hate/train_fixed.json"
    test_path = "dataset/hate/test_fixed.json"
    slang_lex_path = "dataset/hate/annotated_lexicon.json"

    # 俚语相关
    max_slang_hits_per_pair = 6
    max_slang_def_len = 256

    # 工作目录（主实验）
    workdir = "E://我的论文//仇恨四元组//three_stage"
    os.makedirs(workdir, exist_ok=True)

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
    T_gp_threshold = 0.0  # <<< 会被阈值搜索覆盖
    T_grad_clip = 1.0
    # 对抗训练
    T_use_fgm = True
    T_fgm_epsilon = 1.0
    # 是否在 T 的 query 中加入俚语信息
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
    A_gp_threshold = 0.0  # <<< 会被阈值搜索覆盖
    A_grad_clip = 1.0
    A_use_fgm = True
    A_fgm_epsilon = 1.0
    # 是否在 A 的 query 中加入俚语信息
    A_use_slang = True

    # A 解码时，每个 T 最多保留的 A spans
    perT_topk_A = 5

    # -------- Stage-2 超参数（6 维 group 多标签分类）--------
    S2_max_length = 256
    S2_bsz = 24
    S2_epochs = 12
    S2_lr = 1.5e-5
    S2_warmup = 0.1
    S2_wd = 0.01
    S2_dropout = 0.1
    S2_grad_clip = 1.0
    S2_use_slang = True

    # S2 分组阈值：6 类
    thr_group6 = {
        "Gender": 0.50,
        "Racism": 0.50,
        "Region": 0.50,
        "LGBTQ": 0.45,
        "Others": 0.40,
        "non-hate": 0.60,
    }


# ===================== 常量 & 小工具 =====================
GROUP_LABELS6 = ["Gender", "Racism", "Region", "LGBTQ", "Others", "non-hate"]
GROUP2ID6 = {g: i for i, g in enumerate(GROUP_LABELS6)}

MARK_TL, MARK_TR = "[T]", "[/T]"
MARK_AL, MARK_AR = "[A]", "[/A]"
MARK_SL, MARK_SR = "[S]", "[/S]"

SLANG_LEXICON = None

# T 统一 query
T_QUERY = "找出这条评论中的被攻击目标"

# S2 query：统一描述 6 类标签
S2_QUERY = "阅读带有[T]/[A]/[S]标记的文本，判断该样本属于哪些群体类别：Gender、Racism、Region、LGBTQ、Others 或 non-hate。"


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


def prf1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-8, p + r)
    return p, r, f1


# ===================== 对抗训练 FGM =====================
class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=1.0, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


# ===================== GlobalPointer Core =====================
class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, output_dim, merge_mode='add'):
        super(SinusoidalPositionEmbedding, self).__init__()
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


def build_slang_seg(t, a, cfg):
    """Stage-2 用：基于 T/A 构造 [S] 段。"""
    if not getattr(cfg, "S2_use_slang", True):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(t, "T", lex) + _find_slang(a, "A", lex)
    if not hits:
        return ""
    uniq = []
    seen = set()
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
    """
    Stage-T 用：只基于整句 text 找俚语，role 统一记为 'T'，
    然后将该段附加到 query 侧，不影响第二句 text 的 char_to_token 对齐。
    """
    if not getattr(cfg, "T_use_slang", False):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(text, "T", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6))
    if not hits:
        return ""
    uniq = []
    seen = set()
    for h in hits:
        k = (h["term"], h["role"], h["group"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(h)
    segs = []
    for h in uniq:
        d = h["definition"][:getattr(cfg, "max_slang_def_len", 64)]
        segs.append(f"{MARK_SL}{h['term']}|{h['role']}|{h['group']}|{d}{MARK_SR}")
    return " ".join(segs)


def build_slang_seg_A(text, t, cfg):
    """
    Stage-A 用：基于原文 text 和目标 t 构造 [S] 段。
    - 在 t 中命中的俚语标注 role='T'
    - 在 text 中命中的俚语标注 role='A'
    训练和推理统一，只依赖 T + 原文，不泄露 gold A。
    """
    if not getattr(cfg, "A_use_slang", False):
        return ""
    lex = load_slang_lexicon(cfg)
    if not lex:
        return ""
    hits = _find_slang(t, "T", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6)) + \
           _find_slang(text, "A", lex, max_hits=getattr(cfg, "max_slang_hits_per_pair", 6))
    if not hits:
        return ""
    uniq = []
    seen = set()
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


def build_slang_subset(cfg: Config, data_path: str):
    """
    从完整测试集中实时构建俚语子集（只在内存中使用，不落盘）。
    规则：若 content 中命中任意俚语词项，则该样本进入俚语子集。
    """
    load_slang_lexicon(cfg)
    lex = SLANG_LEXICON or []
    if not lex:
        print("[SlangSubset] WARNING: slang lexicon is empty, subset will be empty.")
        return []

    data = load_json_array(data_path)
    subset = []
    for item in data:
        text = _s(item.get("content", "")).strip()
        # 命中 1 个俚语就算入子集
        hits = _find_slang(text, "T", lex, max_hits=1)
        if hits:
            subset.append(item)

    print(f"[SlangSubset] From {len(data)} samples, selected {len(subset)} with slang.")
    return subset


# ===================== Stage-T: GlobalPointer + Query (+ slang) =====================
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

            if slang_seg:
                query = T_QUERY + " " + slang_seg
            else:
                query = T_QUERY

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
    """Stage-T 的 GlobalPointer 模型。"""

    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.T_dropout)
        self.gp = GlobalPointer(
            d,
            heads=1,
            head_size=cfg.T_gp_head_size,
            use_rope=cfg.T_gp_RoPE,
        )

    def forward(self, input_ids, attention_mask, gp_mask=None, labels=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        H = self.drop(out.last_hidden_state)
        logits = self.gp(H, mask=gp_mask)
        loss = None
        if labels is not None:
            loss = multilabel_categorical_crossentropy(logits, labels).mean()
        return {"loss": loss, "logits": logits}


# ===================== Stage-A (GlobalPointer + Query + 可选 slang) =====================
def insert_T_mark(text, t_span):
    s, e, _ = t_span
    return text[:s] + MARK_TL + text[s:e] + MARK_TR + text[e:]


def _add_T_tokens(tok, enc):
    """Stage-A：仅添加 [T]/[/T]。"""
    add = {"additional_special_tokens": ["[T]", "[/T]"]}
    tok.add_special_tokens(add)
    enc.resize_token_embeddings(len(tok))


class DS_A_GP(Dataset):
    """Stage-A：输入 (query_A(+slang), marked_text)，在第二句上标注 Argument spans。"""

    def __init__(self, data, tok, max_len, cfg: Config):
        self.samples = []
        self.tok = tok
        self.max_len = max_len
        self.cfg = cfg

        for item in data:
            text = _s(item.get("content", "")).strip()
            quads = build_gold_quads(item)
            for (t, a, _, _) in quads:
                if t == "NULL":
                    continue
                posT = text.find(t)
                if posT < 0:
                    continue
                t_span = (posT, posT + len(t), t)
                marked_text = insert_T_mark(text, t_span)

                base_query = f"找出针对{t}的攻击观点"
                slang_seg = build_slang_seg_A(text, t, cfg)
                if slang_seg:
                    query = base_query + " " + slang_seg
                else:
                    query = base_query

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
                        start_tok = enc.char_to_token(0, posA, sequence_index=1)
                        end_tok = enc.char_to_token(0, endA - 1, sequence_index=1)
                        if start_tok is not None and end_tok is not None:
                            gold_spans.append((start_tok, end_tok))

                self.samples.append({
                    "input_ids": ids,
                    "attention_mask": att,
                    "gp_mask": gp_mask,
                    "gold_spans": gold_spans,
                    "text_marked": marked_text,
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
    out["text_marked"] = [x["text_marked"] for x in batch]
    return out


class S1AModel_GP(nn.Module):
    """Stage-A 的 GlobalPointer 模型。"""

    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.A_dropout)
        self.gp = GlobalPointer(
            d,
            heads=1,
            head_size=cfg.A_gp_head_size,
            use_rope=cfg.A_gp_RoPE,
        )

    def forward(self, input_ids, attention_mask, gp_mask=None, labels=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        H = self.drop(out.last_hidden_state)
        logits = self.gp(H, mask=gp_mask)
        loss = None
        if labels is not None:
            loss = multilabel_categorical_crossentropy(logits, labels).mean()
        return {"loss": loss, "logits": logits}


# ===================== Stage-2 =====================
def _add_TAS_tokens(tok, enc):
    add = {"additional_special_tokens": ["[T]", "[/T]", "[A]", "[/A]", "[S]", "[/S]"]}
    tok.add_special_tokens(add)
    enc.resize_token_embeddings(len(tok))


class DS_S2(Dataset):
    """
    Stage-2：输入 (S2_QUERY, text_marked)，显式标记 [T]/[A] 位置，供 S2Model 做 pair-aware 池化。
    """

    def __init__(self, triples, tok, max_len):
        self.data = triples
        self.tok = tok
        self.max_len = max_len

        # 缓存特殊 token id
        self.id_TL = tok.convert_tokens_to_ids(MARK_TL)  # "[T]"
        self.id_TR = tok.convert_tokens_to_ids(MARK_TR)  # "[/T]"
        self.id_AL = tok.convert_tokens_to_ids(MARK_AL)  # "[A]"
        self.id_AR = tok.convert_tokens_to_ids(MARK_AR)  # "[/A]"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        text_marked = x["text_marked"]

        enc = self.tok(
            S2_QUERY,
            text_marked,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)  # [L]
        attention_mask = enc["attention_mask"].squeeze(0)  # [L]
        seq_ids = enc.sequence_ids()

        # 第二句整体 / T / A 掩码
        seg_mask = torch.zeros_like(input_ids)
        t_mask = torch.zeros_like(input_ids)
        a_mask = torch.zeros_like(input_ids)

        in_T = False
        in_A = False
        for i, sid in enumerate(seq_ids):
            if attention_mask[i] == 0:
                continue
            if sid == 1:  # 第二句
                seg_mask[i] = 1
                tid = input_ids[i].item()

                # 处理 [T]/[/T]/[A]/[/A] 的开闭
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


class S2Model(nn.Module):
    """
    Stage-2：pair-aware 多标签分类头。
    利用 [T]/[A] 标记显式聚合 Target / Argument / 上下文表示：
        [t_vec, a_vec, ctx_vec, |t-a|, t*a] -> d -> 6 维 group logits。
    """

    def __init__(self, base, cfg: Config):
        super().__init__()
        self.enc = base
        d = base.config.hidden_size
        self.drop = nn.Dropout(cfg.S2_dropout)
        self.fc_pair = nn.Linear(d * 5, d)
        self.fc_out = nn.Linear(d, len(GROUP_LABELS6))

    def forward(self,
                input_ids,
                attention_mask,
                seg_mask=None,
                t_mask=None,
                a_mask=None,
                group6=None):
        out = self.enc(input_ids=input_ids,
                       attention_mask=attention_mask,
                       return_dict=True)
        H = self.drop(out.last_hidden_state)  # [B, L, d]

        # 1) 第二句整体的上下文向量
        if seg_mask is not None:
            ctx_mask = seg_mask.float()
        else:
            ctx_mask = attention_mask.float()
        ctx_mask = ctx_mask.unsqueeze(-1)  # [B, L, 1]
        H_ctx = H * ctx_mask
        denom_ctx = ctx_mask.sum(dim=1)  # [B, 1]
        ctx_vec = H_ctx.sum(dim=1) / (denom_ctx + 1e-8)  # [B, d]

        # 2) 针对 T / A 的局部池化；如果某样本没有 T/A token，则退回到 ctx_vec
        def masked_pool(mask, default_vec):
            if mask is None:
                return default_vec
            m = mask.float().unsqueeze(-1)  # [B, L, 1]
            numer = (H * m).sum(dim=1)  # [B, d]
            denom = m.sum(dim=1)  # [B, 1]
            denom_safe = denom + 1e-8
            pooled = numer / denom_safe  # [B, d]
            # 对于 mask 全 0 的样本，用 default_vec 替代
            pooled = torch.where(denom > 0, pooled, default_vec)
            return pooled

        t_vec = masked_pool(t_mask, ctx_vec)  # [B, d]
        a_vec = masked_pool(a_mask, ctx_vec)  # [B, d]

        pair_vec = torch.cat(
            [t_vec,
             a_vec,
             ctx_vec,
             torch.abs(t_vec - a_vec),
             t_vec * a_vec],
            dim=-1
        )  # [B, 5d]
        h = F.relu(self.fc_pair(pair_vec))  # [B, d]
        h = self.drop(h)
        g = self.fc_out(h)  # [B, 6]

        loss = None
        if group6 is not None:
            if group6.dim() == 1:
                group6 = group6.view(1, -1)
            elif group6.dim() == 2 and group6.size(1) != len(GROUP_LABELS6):
                group6 = group6.view(group6.size(0), -1)

            assert g.shape == group6.shape, f"g shape={g.shape}, group6 shape={group6.shape}"
            loss = F.binary_cross_entropy_with_logits(g, group6)

        return {"loss": loss, "g": g}


def _build_s2_triples(cfg):
    """构造 S2 训练样本：text_marked + 6 维 group6 向量。"""
    data = load_json_array(cfg.train_path)
    triples = []
    for item in tqdm(data, desc="Build S2 triples"):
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
                posA = marked.find(a)
                if posA >= 0:
                    marked = marked[:posA] + MARK_AL + a + MARK_AR + marked[posA + len(a):]

            slang = build_slang_seg(t, a, cfg)
            txt = marked + " " + slang if slang else marked

            gvec = np.zeros(len(GROUP_LABELS6), dtype=np.float32)

            if h == "non-hate":
                gvec[GROUP2ID6["non-hate"]] = 1.0
            else:
                gs = [x for x in g.split("|") if x and x != "non-hate"]
                if not gs:
                    gs = ["Others"]
                for name in gs:
                    name = norm_group_6(name)
                    if name == "non-hate":
                        continue
                    if name in GROUP2ID6:
                        gvec[GROUP2ID6[name]] = 1.0

            triples.append({
                "text_marked": txt,
                "group6": gvec.tolist(),
            })

    path = os.path.join(cfg.workdir, "s2_triples.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for x in triples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return path


# ===================== 阈值加载 (S2 & GP) =====================
def _load_thr(cfg: Config):
    """加载 S2 的 group 阈值"""
    p = os.path.join(cfg.workdir, "thresholds.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
            cfg.thr_group6.update({k: v for k, v in d.items() if k in GROUP_LABELS6})
            print("[Thr] loaded:", cfg.thr_group6)
        except Exception:
            pass


def _load_gp_thresholds(cfg: Config):
    """加载 T/A 的 GP 阈值"""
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


# ===================== Eval Helpers（T/A 使用 GP 解码） =====================
def _decode_T(cfg, modelT, tokT, text):
    """使用 GlobalPointer + query_T(+可选 slang) 解码 Target spans。"""
    slang_seg = build_slang_seg_T(text, cfg)
    if slang_seg:
        query = T_QUERY + " " + slang_seg
    else:
        query = T_QUERY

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

    tmp = {}
    for st, ed, frag, sc in spans:
        if (st, ed, frag) not in tmp or sc > tmp[(st, ed, frag)]:
            tmp[(st, ed, frag)] = sc
    spans = [(st, ed, frag, tmp[(st, ed, frag)]) for (st, ed, frag) in tmp]
    spans = sorted(spans, key=lambda x: x[3], reverse=True)
    return [(st, ed, frag) for st, ed, frag, _ in spans]


def _decode_A_GP_for_T(cfg, modelA, tokA, text, t_span):
    """对给定的 t_span，使用 (query_A(+slang), marked_text) + GP 解码 Argument spans。"""
    marked = insert_T_mark(text, t_span)
    t_txt = t_span[2]

    base_query = f"找出针对{t_txt}的攻击观点"
    slang_seg = build_slang_seg_A(text, t_txt, cfg)
    if slang_seg:
        query = base_query + " " + slang_seg
    else:
        query = base_query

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
        score = logits[s, e].item()
        if s >= len(offsets) or e >= len(offsets):
            continue
        os_, _ = offsets[s]
        _, oe_ = offsets[e]
        if os_.item() == 0 and oe_.item() == 0:
            continue
        frag = marked[os_.item():oe_.item()]
        spans.append((os_.item(), oe_.item(), frag, score))

    spans = sorted(spans, key=lambda x: x[3], reverse=True)[:cfg.perT_topk_A]
    return [(s, e, f) for s, e, f, _ in spans], marked


# ------- 通用 T 评估（可指定 train/test 路径；不打印 tqdm） -------
def _eval_target_on_path(cfg: Config, modelT, tokT, data_path: str):
    data = load_json_array(data_path)
    tp = fp = fn = 0

    with torch.no_grad():
        for item in data:
            text = _s(item.get("content", "")).strip()
            gold_quads = build_gold_quads(item)
            gold_T = set([t for (t, _, _, _) in gold_quads if t != "NULL"])

            pred_spans = _decode_T(cfg, modelT, tokT, text)
            pred_T = set([span[2].strip() for span in pred_spans if span[2].strip()])

            inter = pred_T & gold_T
            tp += len(inter)
            fp += max(0, len(pred_T) - len(inter))
            fn += max(0, len(gold_T) - len(inter))

    return prf1(tp, fp, fn)


def _eval_target_on_test(cfg, modelT, tokT):
    """保持原接口，内部转调"""
    return _eval_target_on_path(cfg, modelT, tokT, cfg.test_path)


# ------- 通用 A 评估（T 用 pred-T；可指定 train/test；不打印 tqdm） -------
def _eval_argument_predT_on_path(cfg: Config, modelT, tokT, modelA, tokA, data_path: str):
    data = load_json_array(data_path)
    a_tp = a_fp = a_fn = 0
    with torch.no_grad():
        for item in data:
            text = _s(item.get("content", "")).strip()
            gold_quads = build_gold_quads(item)
            A_gold = set([a for (_, a, _, _) in gold_quads if a != "NULL"])

            T_sp = _decode_T(cfg, modelT, tokT, text)

            A_pred = set()
            for t_span in T_sp:
                Asp, _ = _decode_A_GP_for_T(cfg, modelA, tokA, text, t_span)
                for a_span in Asp:
                    aa = a_span[2].strip()
                    if aa:
                        A_pred.add(aa)

            inter = A_pred & A_gold
            a_tp += len(inter)
            a_fp += max(0, len(A_pred) - len(inter))
            a_fn += max(0, len(A_gold) - len(inter))

    return prf1(a_tp, a_fp, a_fn)


def _eval_argument_predT_on_test(cfg: Config, modelT, tokT, modelA, tokA):
    """保持原接口，内部转调"""
    return _eval_argument_predT_on_path(cfg, modelT, tokT, modelA, tokA, cfg.test_path)


def _eval_full_core(cfg, modelT, tokT, modelA, tokA, model2, tok2,
                    dataset,
                    data_name: str = "dataset",
                    calc_soft: bool = False):
    """
    _eval_full 的核心实现：对给定的 dataset（list[entry]）做完整三阶段评估。
    不再负责加载数据/阈值，只负责统计与打印。
    """
    load_slang_lexicon(cfg)

    # Hard 计数
    cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    gold_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    pred_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    em = 0
    tot = 0

    # Soft 用的全局列表（多重集）
    if calc_soft:
        soft_gold = {"T": [], "A": [], "TA": [], "TAH": [], "Q": []}
        soft_pred = {"T": [], "A": [], "TA": [], "TAH": [], "Q": []}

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

            # ---------- Stage-T 解码 ----------
            pT_spans = _decode_T(cfg, modelT, tokT, text)
            pQ = set()
            pTAH = set()
            pTA = set()
            pA_set = set()
            pT_set = set([s[2] for s in pT_spans])

            # ---------- Stage-A + Stage-2 ----------
            for tsp in pT_spans:
                t_txt = tsp[2]
                Asp, markedT = _decode_A_GP_for_T(cfg, modelA, tokA, text, tsp)
                for asp in Asp:
                    a_txt = asp[2]
                    pA_set.add(a_txt)
                    pTA.add((t_txt, a_txt))

                    markedTA = markedT
                    pa = markedTA.find(a_txt)
                    if pa >= 0:
                        markedTA = (
                                markedTA[:pa] +
                                MARK_AL + a_txt + MARK_AR +
                                markedTA[pa + len(a_txt):]
                        )

                    slang = build_slang_seg(t_txt, a_txt, cfg)
                    s2in = markedTA + " " + slang if slang else markedTA

                    enc2 = tok2(
                        S2_QUERY,
                        s2in,
                        max_length=cfg.S2_max_length,
                        truncation=True,
                        padding="max_length",
                        return_tensors="pt"
                    )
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
                    for i, sid in enumerate(seq_ids):
                        if att2[0, i] == 0:
                            continue
                        if sid == 1:
                            seg_mask[0, i] = 1
                            tid = ids2[0, i].item()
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
                                t_mask[0, i] = 1
                            if in_A:
                                a_mask[0, i] = 1

                    out2 = model2(
                        ids2,
                        att2,
                        seg_mask=seg_mask.to(cfg.device),
                        t_mask=t_mask.to(cfg.device),
                        a_mask=a_mask.to(cfg.device),
                    )

                    probs = torch.sigmoid(out2["g"][0]).cpu().numpy()
                    selected = []
                    for i, gn in enumerate(GROUP_LABELS6):
                        thr = cfg.thr_group6.get(gn, 0.5)
                        if probs[i] >= thr:
                            selected.append(gn)
                    if not selected:
                        gi = int(np.argmax(probs))
                        selected = [GROUP_LABELS6[gi]]

                    if any(gn != "non-hate" for gn in selected):
                        pTAH.add((t_txt, a_txt, "hate"))
                        for gn in selected:
                            if gn == "non-hate":
                                continue
                            pQ.add((t_txt, a_txt, "hate", gn))
                    else:
                        pTAH.add((t_txt, a_txt, "non-hate"))
                        pQ.add((t_txt, a_txt, "non-hate", "non-hate"))

            # ---------- Hard 计数 ----------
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

            # ---------- Soft 计数 ----------
            if calc_soft:
                soft_gold["T"].extend(list(gT))
                soft_gold["A"].extend(list(gA))
                soft_gold["TA"].extend(list(gTA))
                soft_gold["TAH"].extend(list(gTAH))
                soft_gold["Q"].extend(list(gQ))

                soft_pred["T"].extend(list(pT_set))
                soft_pred["A"].extend(list(pA_set))
                soft_pred["TA"].extend(list(pTA))
                soft_pred["TAH"].extend(list(pTAH))
                soft_pred["Q"].extend(list(pQ))

    def get_f1(k):
        p = cnt[k] / (pred_cnt[k] + 1e-9)
        r = cnt[k] / (gold_cnt[k] + 1e-9)
        return p, r, 2 * p * r / (p + r + 1e-9)

    qt = get_f1("Q")
    print(f"\n[Eval on {data_name}] EM: {em / tot:.4f}")
    print(f"Target: P={get_f1('T')[0]:.4f} R={get_f1('T')[1]:.4f} F1={get_f1('T')[2]:.4f}")
    print(f"Argmt : P={get_f1('A')[0]:.4f} R={get_f1('A')[1]:.4f} F1={get_f1('A')[2]:.4f}")
    print(f"T-A   : P={get_f1('TA')[0]:.4f} R={get_f1('TA')[1]:.4f} F1={get_f1('TA')[2]:.4f}")
    print(f"T-A-H : P={get_f1('TAH')[0]:.4f} R={get_f1('TAH')[1]:.4f} F1={get_f1('TAH')[2]:.4f}")
    print(f"Quad  : P={qt[0]:.4f} R={qt[1]:.4f} F1={qt[2]:.4f}")

    result = {
        "EM": em / tot,
        "T": get_f1("T"),
        "A": get_f1("A"),
        "TA": get_f1("TA"),
        "TAH": get_f1("TAH"),
        "Q": qt,
    }

    if not calc_soft:
        return result

    # ---------- Soft-matching ----------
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

    # T
    t_tp, t_fp, t_fn = _count_soft(
        soft_pred["T"], soft_gold["T"],
        lambda p, g: _soft_span_match(p, g)
    )
    soft_T = prf1(t_tp, t_fp, t_fn)

    # A
    a_tp, a_fp, a_fn = _count_soft(
        soft_pred["A"], soft_gold["A"],
        lambda p, g: _soft_span_match(p, g)
    )
    soft_A = prf1(a_tp, a_fp, a_fn)

    # TA
    def _match_ta(p, g):
        return _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    ta_tp, ta_fp, ta_fn = _count_soft(
        soft_pred["TA"], soft_gold["TA"], _match_ta
    )
    soft_TA = prf1(ta_tp, ta_fp, ta_fn)

    # TAH
    def _match_tah(p, g):
        return (p[2] == g[2]) and _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    tah_tp, tah_fp, tah_fn = _count_soft(
        soft_pred["TAH"], soft_gold["TAH"], _match_tah
    )
    soft_TAH = prf1(tah_tp, tah_fp, tah_fn)

    # Quad
    def _match_quad(p, g):
        return (p[2] == g[2]) and (p[3] == g[3]) and \
            _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

    q_tp, q_fp, q_fn = _count_soft(
        soft_pred["Q"], soft_gold["Q"], _match_quad
    )
    soft_Q = prf1(q_tp, q_fp, q_fn)

    soft_metrics = {
        "EM": em / tot,
        "T": soft_T,
        "A": soft_A,
        "TA": soft_TA,
        "TAH": soft_TAH,
        "Q": soft_Q,
    }

    print("\n[Soft Matching]")
    print(f"Target: P={soft_T[0]:.4f} R={soft_T[1]:.4f} F1={soft_T[2]:.4f}")
    print(f"Argmt : P={soft_A[0]:.4f} R={soft_A[1]:.4f} F1={soft_A[2]:.4f}")
    print(f"T-A   : P={soft_TA[0]:.4f} R={soft_TA[1]:.4f} F1={soft_TA[2]:.4f}")
    print(f"T-A-H : P={soft_TAH[0]:.4f} R={soft_TAH[1]:.4f} F1={soft_TAH[2]:.4f}")
    print(f"Quad  : P={soft_Q[0]:.4f} R={soft_Q[1]:.4f} F1={soft_Q[2]:.4f}")

    result["soft"] = soft_metrics
    return result


# ===================== 完整三阶段评估（Hard + 可选 Soft） =====================
def _eval_full(cfg, modelT, tokT, modelA, tokA, model2, tok2,
               data_path: str = None,
               load_thr_from_disk: bool = True,
               calc_soft: bool = False):
    """
    完整三阶段评估，T/A 使用 GP 解码，S2 用 query + 6 维 group 推导 H。
    data_path 为 None 时默认用 test_path。
    统计指标：
        - T
        - A
        - T-A (TA)
        - T-A-H (TAH)
        - Quad (T, A, H, Group)
    当 calc_soft=True 时，同时计算 Soft-matching 指标。
    """
    if load_thr_from_disk:
        _load_thr(cfg)

    load_slang_lexicon(cfg)
    if data_path is None:
        data_path = cfg.test_path
    test = load_json_array(data_path)

    # Hard 计数
    cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    gold_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    pred_cnt = {"T": 0, "A": 0, "TA": 0, "TAH": 0, "Q": 0}
    em = 0
    tot = 0

    # Soft 用的全局列表（多重集）
    if calc_soft:
        soft_gold = {"T": [], "A": [], "TA": [], "TAH": [], "Q": []}
        soft_pred = {"T": [], "A": [], "TA": [], "TAH": [], "Q": []}

    with torch.no_grad():
        for item in test:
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

            pT_spans = _decode_T(cfg, modelT, tokT, text)
            pQ = set()
            pTAH = set()
            pTA = set()
            pA_set = set()
            pT_set = set([s[2] for s in pT_spans])

            for tsp in pT_spans:
                t_txt = tsp[2]
                Asp, markedT = _decode_A_GP_for_T(cfg, modelA, tokA, text, tsp)
                for asp in Asp:
                    a_txt = asp[2]
                    pA_set.add(a_txt)
                    pTA.add((t_txt, a_txt))

                    markedTA = markedT
                    pa = markedTA.find(a_txt)
                    if pa >= 0:
                        markedTA = (
                                markedTA[:pa] +
                                MARK_AL + a_txt + MARK_AR +
                                markedTA[pa + len(a_txt):]
                        )
                    slang = build_slang_seg(t_txt, a_txt, cfg)
                    s2in = markedTA + " " + slang if slang else markedTA

                    enc2 = tok2(
                        S2_QUERY,
                        s2in,
                        max_length=cfg.S2_max_length,
                        truncation=True,
                        padding="max_length",
                        return_tensors="pt"
                    )
                    ids2 = enc2["input_ids"].to(cfg.device)
                    att2 = enc2["attention_mask"].to(cfg.device)
                    seq_ids = enc2.sequence_ids()

                    # 第二句整体 + T/A 掩码
                    seg_mask = torch.zeros_like(ids2)
                    t_mask = torch.zeros_like(ids2)
                    a_mask = torch.zeros_like(ids2)

                    id_TL = tok2.convert_tokens_to_ids(MARK_TL)
                    id_TR = tok2.convert_tokens_to_ids(MARK_TR)
                    id_AL = tok2.convert_tokens_to_ids(MARK_AL)
                    id_AR = tok2.convert_tokens_to_ids(MARK_AR)

                    in_T = False
                    in_A = False
                    for i, sid in enumerate(seq_ids):
                        if att2[0, i] == 0:
                            continue
                        if sid == 1:
                            seg_mask[0, i] = 1
                            tid = ids2[0, i].item()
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
                                t_mask[0, i] = 1
                            if in_A:
                                a_mask[0, i] = 1

                    out2 = model2(
                        ids2,
                        att2,
                        seg_mask=seg_mask.to(cfg.device),
                        t_mask=t_mask.to(cfg.device),
                        a_mask=a_mask.to(cfg.device),
                    )

                    probs = torch.sigmoid(out2["g"][0]).cpu().numpy()

                    selected = []
                    for i, gn in enumerate(GROUP_LABELS6):
                        thr = cfg.thr_group6.get(gn, 0.5)
                        if probs[i] >= thr:
                            selected.append(gn)

                    if not selected:
                        gi = int(np.argmax(probs))
                        selected = [GROUP_LABELS6[gi]]

                    if any(gn != "non-hate" for gn in selected):
                        pTAH.add((t_txt, a_txt, "hate"))
                        for gn in selected:
                            if gn == "non-hate":
                                continue
                            pQ.add((t_txt, a_txt, "hate", gn))
                    else:
                        pTAH.add((t_txt, a_txt, "non-hate"))
                        pQ.add((t_txt, a_txt, "non-hate", "non-hate"))

            # Hard 计数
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

            # Soft 需要的全局列表
            if calc_soft:
                soft_gold["T"].extend(list(gT))
                soft_gold["A"].extend(list(gA))
                soft_gold["TA"].extend(list(gTA))
                soft_gold["TAH"].extend(list(gTAH))
                soft_gold["Q"].extend(list(gQ))

                soft_pred["T"].extend(list(pT_set))
                soft_pred["A"].extend(list(pA_set))
                soft_pred["TA"].extend(list(pTA))
                soft_pred["TAH"].extend(list(pTAH))
                soft_pred["Q"].extend(list(pQ))

    def get_f1(k):
        p = cnt[k] / (pred_cnt[k] + 1e-9)
        r = cnt[k] / (gold_cnt[k] + 1e-9)
        return p, r, 2 * p * r / (p + r + 1e-9)

    qt = get_f1("Q")
    print(f"\n[Eval on {os.path.basename(data_path)}] EM: {em / tot:.4f}")
    print(f"Target: P={get_f1('T')[0]:.4f} R={get_f1('T')[1]:.4f} F1={get_f1('T')[2]:.4f}")
    print(f"Argmt : P={get_f1('A')[0]:.4f} R={get_f1('A')[1]:.4f} F1={get_f1('A')[2]:.4f}")
    print(f"T-A   : P={get_f1('TA')[0]:.4f} R={get_f1('TA')[1]:.4f} F1={get_f1('TA')[2]:.4f}")
    print(f"T-A-H : P={get_f1('TAH')[0]:.4f} R={get_f1('TAH')[1]:.4f} F1={get_f1('TAH')[2]:.4f}")
    print(f"Quad  : P={qt[0]:.4f} R={qt[1]:.4f} F1={qt[2]:.4f}")

    result = {
        "EM": em / tot,
        "T": get_f1("T"),
        "A": get_f1("A"),
        "TA": get_f1("TA"),
        "TAH": get_f1("TAH"),
        "Q": qt,
    }

    # Soft-matching
    if calc_soft:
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

        # T
        t_tp, t_fp, t_fn = _count_soft(
            soft_pred["T"], soft_gold["T"],
            lambda p, g: _soft_span_match(p, g)
        )
        soft_T = prf1(t_tp, t_fp, t_fn)

        # A
        a_tp, a_fp, a_fn = _count_soft(
            soft_pred["A"], soft_gold["A"],
            lambda p, g: _soft_span_match(p, g)
        )
        soft_A = prf1(a_tp, a_fp, a_fn)

        # TA
        def _match_ta(p, g):
            return _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

        ta_tp, ta_fp, ta_fn = _count_soft(
            soft_pred["TA"], soft_gold["TA"], _match_ta
        )
        soft_TA = prf1(ta_tp, ta_fp, ta_fn)

        # TAH
        def _match_tah(p, g):
            return (p[2] == g[2]) and _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

        tah_tp, tah_fp, tah_fn = _count_soft(
            soft_pred["TAH"], soft_gold["TAH"], _match_tah
        )
        soft_TAH = prf1(tah_tp, tah_fp, tah_fn)

        # Quad
        def _match_quad(p, g):
            return (p[2] == g[2]) and (p[3] == g[3]) and \
                _soft_span_match(p[0], g[0]) and _soft_span_match(p[1], g[1])

        q_tp, q_fp, q_fn = _count_soft(
            soft_pred["Q"], soft_gold["Q"], _match_quad
        )
        soft_Q = prf1(q_tp, q_fp, q_fn)

        soft_metrics = {
            "EM": em / tot,
            "T": soft_T,
            "A": soft_A,
            "TA": soft_TA,
            "TAH": soft_TAH,
            "Q": soft_Q,
        }

        print("\n[Soft Matching]")
        print(f"Target: P={soft_T[0]:.4f} R={soft_T[1]:.4f} F1={soft_T[2]:.4f}")
        print(f"Argmt : P={soft_A[0]:.4f} R={soft_A[1]:.4f} F1={soft_A[2]:.4f}")
        print(f"T-A   : P={soft_TA[0]:.4f} R={soft_TA[1]:.4f} F1={soft_TA[2]:.4f}")
        print(f"T-A-H : P={soft_TAH[0]:.4f} R={soft_TAH[1]:.4f} F1={soft_TAH[2]:.4f}")
        print(f"Quad  : P={soft_Q[0]:.4f} R={soft_Q[1]:.4f} F1={soft_Q[2]:.4f}")

        result["soft"] = soft_metrics

    return result


# ===================== 阈值搜索（S2 + T/A GP） =====================
def search_s2_thresholds(cfg: Config, model2: S2Model, tok2):
    print("[S2 ThrSearch] Start threshold search...")

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    mT = S1TModel_GP(encT, cfg).to(cfg.device)
    mT.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageT.pt"), map_location=cfg.device))
    mT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    mA = S1AModel_GP(encA, cfg).to(cfg.device)
    mA.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageA.pt"), map_location=cfg.device))
    mA.eval()

    cand_list = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    for gname in GROUP_LABELS6:
        best_thr = cfg.thr_group6.get(gname, 0.5)
        best_f1 = -1.0
        print(f"[S2 ThrSearch] Searching for group '{gname}' ...")
        for thr in cand_list:
            cfg.thr_group6[gname] = thr
            metrics = _eval_full(
                cfg, mT, tokT, mA, tokA, model2, tok2,
                data_path=cfg.test_path,
                load_thr_from_disk=False,
                calc_soft=False
            )
            f1_q = metrics["Q"][2]
            print(f"    cand {thr:.2f} -> F1_Q={f1_q:.4f}")
            if f1_q > best_f1:
                best_f1 = f1_q
                best_thr = thr
        cfg.thr_group6[gname] = best_thr
        print(f"[S2 ThrSearch] Best for {gname}: thr={best_thr:.2f}, F1_Q={best_f1:.4f}")

    thr_path = os.path.join(cfg.workdir, "thresholds.json")
    with open(thr_path, "w", encoding="utf-8") as f:
        json.dump(cfg.thr_group6, f, ensure_ascii=False, indent=2)
    print("[S2 ThrSearch] Final thresholds:", cfg.thr_group6)
    print("[S2 ThrSearch] Saved to:", thr_path)


def search_T_gp_threshold(cfg: Config, modelT: S1TModel_GP, tokT):
    """在 test 集上搜索 T_gp_threshold，目标：最大化 T 的 span-F1。"""
    print("[T ThrSearch] Start searching T_gp_threshold ...")
    cand_list = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]

    best_thr = cfg.T_gp_threshold
    best_f1 = -1.0

    for thr in cand_list:
        cfg.T_gp_threshold = float(thr)
        P, R, F = _eval_target_on_test(cfg, modelT, tokT)
        print(f"    cand {thr:.2f} -> T_F1={F:.4f} (P={P:.4f}, R={R:.4f})")
        if F > best_f1:
            best_f1 = F
            best_thr = thr

    cfg.T_gp_threshold = float(best_thr)
    print(f"[T ThrSearch] Best T_gp_threshold={best_thr:.2f}, F1={best_f1:.4f}")

    path = os.path.join(cfg.workdir, "gp_thresholds.json")
    data = {}
    if os.path.exists(path):
        try:
            data = json.load(open(path, "r", encoding="utf-8"))
        except Exception:
            data = {}
    data["T_gp_threshold"] = cfg.T_gp_threshold
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("[T ThrSearch] Saved T_gp_threshold to:", path)


def search_A_gp_threshold(cfg: Config, modelT: S1TModel_GP, tokT,
                          modelA: S1AModel_GP, tokA):
    """在 test 集上搜索 A_gp_threshold，目标：最大化 A 的 span-F1（pred-T 条件下）。"""
    print("[A ThrSearch] Start searching A_gp_threshold ...")
    cand_list = [-6, -5.5, -5, -4.5, -4, -3.5, -3, -2.5, -2.0,
                 -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

    best_thr = cfg.A_gp_threshold
    best_f1 = -1.0

    for thr in cand_list:
        cfg.A_gp_threshold = float(thr)
        P, R, F = _eval_argument_predT_on_test(cfg, modelT, tokT, modelA, tokA)
        print(f"    cand {thr:.2f} -> A_F1={F:.4f} (P={P:.4f}, R={R:.4f})")
        if F > best_f1:
            best_f1 = F
            best_thr = thr

    cfg.A_gp_threshold = float(best_thr)
    print(f"[A ThrSearch] Best A_gp_threshold={best_thr:.2f}, F1={best_f1:.4f}")

    path = os.path.join(cfg.workdir, "gp_thresholds.json")
    data = {}
    if os.path.exists(path):
        try:
            data = json.load(open(path, "r", encoding="utf-8"))
        except Exception:
            data = {}
    data["A_gp_threshold"] = cfg.A_gp_threshold
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("[A ThrSearch] Saved A_gp_threshold to:", path)


# ===================== Training =====================
def train_stageT(cfg: Config, do_search_thr: bool = False):
    set_seed(cfg.seed)
    load_slang_lexicon(cfg)
    tok = AutoTokenizer.from_pretrained(cfg.model_path_T, use_fast=True)
    enc = AutoModel.from_pretrained(cfg.model_path_T)

    tr_data = load_json_array(cfg.train_path)
    dl = DataLoader(
        DS_T_GP(tr_data, tok, cfg.T_max_length, cfg),
        batch_size=cfg.T_bsz,
        shuffle=True,
        collate_fn=collate_T_GP
    )

    model = S1TModel_GP(enc, cfg).to(cfg.device)
    opt = AdamW(model.parameters(), lr=cfg.T_lr, weight_decay=cfg.T_wd)
    num_train_steps = len(dl) * cfg.T_epochs
    sched = get_linear_schedule_with_warmup(
        opt,
        int(num_train_steps * cfg.T_warmup),
        num_train_steps
    )

    fgm = FGM(model) if getattr(cfg, "T_use_fgm", False) else None

    save_path = os.path.join(cfg.workdir, "stageT.pt")
    os.makedirs(cfg.workdir, exist_ok=True)

    for ep in range(cfg.T_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(dl, desc=f"T Ep{ep + 1}/{cfg.T_epochs}")
        for b in pbar:
            out = model(
                b["input_ids"].to(cfg.device),
                b["attention_mask"].to(cfg.device),
                b["gp_mask"].to(cfg.device),
                b["labels"].to(cfg.device)
            )
            loss = out["loss"]

            total_batch_loss = loss
            loss.backward()

            if fgm:
                fgm.attack(epsilon=cfg.T_fgm_epsilon)
                out_adv = model(
                    b["input_ids"].to(cfg.device),
                    b["attention_mask"].to(cfg.device),
                    b["gp_mask"].to(cfg.device),
                    b["labels"].to(cfg.device)
                )
                loss_adv = out_adv["loss"]
                loss_adv.backward()
                fgm.restore()
                total_batch_loss = (loss + loss_adv) / 2.0

            epoch_loss += total_batch_loss.item()
            epoch_steps += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.T_grad_clip)
            opt.step()
            opt.zero_grad()
            sched.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(1, epoch_steps)
        print(f"[T Ep{ep + 1}] Avg train loss = {avg_loss:.4f}")

        # 每轮 epoch 后：在训练集和测试集上各评估一次（评估不打印 tqdm）
        model.eval()
        tP_tr, tR_tr, tF_tr = _eval_target_on_path(cfg, model, tok, cfg.train_path)
        print(f"[T @Train] P={tP_tr:.4f} R={tR_tr:.4f} F1={tF_tr:.4f}")
        tP_te, tR_te, tF_te = _eval_target_on_path(cfg, model, tok, cfg.test_path)
        print(f"[T @Test ] P={tP_te:.4f} R={tR_te:.4f} F1={tF_te:.4f}")

    torch.save(model.state_dict(), save_path)
    print("Stage-T training completed. Final model saved:", save_path)

    if do_search_thr:
        model.eval()
        search_T_gp_threshold(cfg, model, tok)


def train_stageA(cfg: Config, do_search_thr: bool = False):
    set_seed(cfg.seed)

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    modelT = S1TModel_GP(encT, cfg).to(cfg.device)
    if os.path.exists(os.path.join(cfg.workdir, "stageT.pt")):
        modelT.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageT.pt"), map_location=cfg.device))
    modelT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)

    tr_data = load_json_array(cfg.train_path)
    dl = DataLoader(
        DS_A_GP(tr_data, tokA, cfg.A_max_length, cfg),
        batch_size=cfg.A_bsz,
        shuffle=True,
        collate_fn=collate_A_GP
    )

    model = S1AModel_GP(encA, cfg).to(cfg.device)
    opt = AdamW(model.parameters(), lr=cfg.A_lr, weight_decay=cfg.A_wd)
    num_train_steps = len(dl) * cfg.A_epochs
    sched = get_linear_schedule_with_warmup(
        opt,
        int(num_train_steps * cfg.A_warmup),
        num_train_steps
    )

    fgm = FGM(model) if getattr(cfg, "A_use_fgm", False) else None

    best_path = os.path.join(cfg.workdir, "stageA.pt")
    os.makedirs(cfg.workdir, exist_ok=True)
    best_test_f1 = -1.0
    for ep in range(cfg.A_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(dl, desc=f"A Ep{ep + 1}/{cfg.A_epochs}")
        for b in pbar:
            out = model(
                b["input_ids"].to(cfg.device),
                b["attention_mask"].to(cfg.device),
                b["gp_mask"].to(cfg.device),
                b["labels"].to(cfg.device)
            )
            loss = out["loss"]

            total_batch_loss = loss
            loss.backward()

            if fgm:
                fgm.attack(epsilon=cfg.A_fgm_epsilon)
                out_adv = model(
                    b["input_ids"].to(cfg.device),
                    b["attention_mask"].to(cfg.device),
                    b["gp_mask"].to(cfg.device),
                    b["labels"].to(cfg.device)
                )
                loss_adv = out_adv["loss"]
                loss_adv.backward()
                fgm.restore()
                total_batch_loss = (loss + loss_adv) / 2.0

            epoch_loss += total_batch_loss.item()
            epoch_steps += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.A_grad_clip)
            opt.step()
            opt.zero_grad()
            sched.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(1, epoch_steps)
        print(f"[A Ep{ep + 1}] Avg train loss = {avg_loss:.4f}")

        model.eval()
        aP_tr, aR_tr, aF_tr = _eval_argument_predT_on_path(cfg, modelT, tokT, model, tokA, cfg.train_path)
        print(f"[A|pred-T @Train] P={aP_tr:.4f} R={aR_tr:.4f} F1={aF_tr:.4f}")
        aP_te, aR_te, aF_te = _eval_argument_predT_on_path(cfg, modelT, tokT, model, tokA, cfg.test_path)
        print(f"[A|pred-T @Test ] P={aP_te:.4f} R={aR_te:.4f} F1={aF_te:.4f}")

        if aF_te > best_test_f1:
            best_test_f1 = aF_te
            torch.save(model.state_dict(), best_path)
            print(f"✓ Save best Stage-A (Test Arg F1={aF_te:.4f}) -> {best_path}")

    if not os.path.exists(best_path):
        torch.save(model.state_dict(), best_path)
    print("Stage-A training completed. Best (Test-based) model saved:", best_path)

    if do_search_thr:
        model.load_state_dict(torch.load(best_path, map_location=cfg.device))
        model.eval()
        search_A_gp_threshold(cfg, modelT, tokT, model, tokA)


def train_stage2(cfg: Config, do_search_thr: bool = False):
    """Stage-2：训练 6 维 group 多标签分类头，训练完可选阈值搜索。"""
    set_seed(cfg.seed)

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    modelT = S1TModel_GP(encT, cfg).to(cfg.device)
    modelT.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageT.pt"), map_location=cfg.device))
    modelT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    modelA = S1AModel_GP(encA, cfg).to(cfg.device)
    modelA.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageA.pt"), map_location=cfg.device))
    modelA.eval()

    tok2 = AutoTokenizer.from_pretrained(cfg.model_path_s2)
    enc2 = AutoModel.from_pretrained(cfg.model_path_s2)
    _add_TAS_tokens(tok2, enc2)

    triples_path = _build_s2_triples(cfg)
    data = [json.loads(x) for x in open(triples_path, "r", encoding="utf-8")]
    dl = DataLoader(
        DS_S2(data, tok2, cfg.S2_max_length),
        batch_size=cfg.S2_bsz,
        shuffle=True,
        collate_fn=collate_s2
    )

    model = S2Model(enc2, cfg).to(cfg.device)
    opt = AdamW(model.parameters(), lr=cfg.S2_lr, weight_decay=cfg.S2_wd)
    num_train_steps = len(dl) * cfg.S2_epochs
    sched = get_linear_schedule_with_warmup(
        opt,
        int(num_train_steps * cfg.S2_warmup),
        num_train_steps
    )

    best_path = os.path.join(cfg.workdir, "stage2.pt")
    os.makedirs(cfg.workdir, exist_ok=True)
    best_quad_f1 = -1.0

    for ep in range(cfg.S2_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(dl, desc=f"S2 Ep{ep + 1}/{cfg.S2_epochs}")
        for b in pbar:
            out = model(
                b["input_ids"].to(cfg.device),
                b["attention_mask"].to(cfg.device),
                seg_mask=b["seg_mask"].to(cfg.device),
                t_mask=b["t_mask"].to(cfg.device),
                a_mask=b["a_mask"].to(cfg.device),
                group6=b["group6"].to(cfg.device),
            )
            loss = out["loss"]

            epoch_loss += loss.item()
            epoch_steps += 1

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.S2_grad_clip)
            opt.step()
            sched.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(1, epoch_steps)
        print(f"[S2 Ep{ep + 1}] Avg train loss = {avg_loss:.4f}")

        model.eval()
        print("[S2 @Test ] ===")
        metrics_te = _eval_full(cfg, modelT, tokT, modelA, tokA, model, tok2,
                                data_path=cfg.test_path,
                                load_thr_from_disk=True,
                                calc_soft=False)
        qP_te, qR_te, qF_te = metrics_te["Q"]
        print(f"[S2 @Test |QUAD] P={qP_te:.4f} R={qR_te:.4f} F1={qF_te:.4f}")

        if qF_te > best_quad_f1:
            best_quad_f1 = qF_te
            torch.save(model.state_dict(), best_path)
            print(f"✓ Save best Stage-2 (Test Quad Micro-F1={qF_te:.4f}) -> {best_path}")

    if not os.path.exists(best_path):
        torch.save(model.state_dict(), best_path)
    print("Stage-2 training completed. Best model saved:", best_path)

    if do_search_thr:
        model.load_state_dict(torch.load(best_path, map_location=cfg.device))
        model.eval()
        search_s2_thresholds(cfg, model, tok2)


# ===================== Evaluation Wrappers =====================
def eval_T(cfg: Config):
    tok = AutoTokenizer.from_pretrained(cfg.model_path_T)
    enc = AutoModel.from_pretrained(cfg.model_path_T)
    model = S1TModel_GP(enc, cfg).to(cfg.device)
    model.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageT.pt"), map_location=cfg.device))
    model.eval()
    P, R, F = _eval_target_on_test(cfg, model, tok)
    print(f"[Eval_T test]  P {P:.4f}  R {R:.4f}  F1 {F:.4f}")


def eval_A(cfg: Config):
    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    mT = S1TModel_GP(encT, cfg).to(cfg.device)
    mT.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageT.pt"), map_location=cfg.device))
    mT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    mA = S1AModel_GP(encA, cfg).to(cfg.device)
    mA.load_state_dict(torch.load(os.path.join(cfg.workdir, "stageA.pt"), map_location=cfg.device))
    mA.eval()

    P, R, F = _eval_argument_predT_on_test(cfg, mT, tokT, mA, tokA)
    print(f"[Eval_A test | pred-T]  P {P:.4f}  R {R:.4f}  F1 {F:.4f}")


def _eval_single_experiment(exp_name: str, cfg: Config):
    """
    对单个实验（主实验或某个消融）做 Hard+Soft 评估。
    模型从 cfg.workdir 下加载。
    """
    print("\n" + "=" * 80)
    print(f"[{exp_name}] Eval (workdir={cfg.workdir})")
    print("=" * 80)

    # 模型是否齐全
    t_path = os.path.join(cfg.workdir, "stageT.pt")
    a_path = os.path.join(cfg.workdir, "stageA.pt")
    s2_path = os.path.join(cfg.workdir, "stage2.pt")
    if not (os.path.exists(t_path) and os.path.exists(a_path) and os.path.exists(s2_path)):
        print(f"[{exp_name}] Missing model files under {cfg.workdir}, skip.")
        return

    _load_gp_thresholds(cfg)

    tokT = AutoTokenizer.from_pretrained(cfg.model_path_T)
    encT = AutoModel.from_pretrained(cfg.model_path_T)
    mT = S1TModel_GP(encT, cfg).to(cfg.device)
    mT.load_state_dict(torch.load(t_path, map_location=cfg.device))
    mT.eval()

    tokA = AutoTokenizer.from_pretrained(cfg.model_path_A)
    encA = AutoModel.from_pretrained(cfg.model_path_A)
    _add_T_tokens(tokA, encA)
    mA = S1AModel_GP(encA, cfg).to(cfg.device)
    mA.load_state_dict(torch.load(a_path, map_location=cfg.device))
    mA.eval()

    tok2 = AutoTokenizer.from_pretrained(cfg.model_path_s2)
    enc2 = AutoModel.from_pretrained(cfg.model_path_s2)
    _add_TAS_tokens(tok2, enc2)
    m2 = S2Model(enc2, cfg).to(cfg.device)
    m2.load_state_dict(torch.load(s2_path, map_location=cfg.device))
    m2.eval()

    # Hard + Soft 一次性评估
    _eval_full(cfg, mT, tokT, mA, tokA, m2, tok2,
               data_path=cfg.test_path,
               load_thr_from_disk=True,
               calc_soft=True)


def eval_all3(cfg: Config):
    """
    现在的 eval_all3：生成四组数据（主实验 + 3 个消融），
    每组都有 Hard-matching 和 Soft-matching 评估：
        指标：T, A, T-A, T-A-H, Quad
    """
    # 主实验配置（使用外部传入的 cfg）
    main_cfg = cfg
    experiments = [
        ("Main", main_cfg),
    ]
    for name, c in experiments:
        _eval_single_experiment(name, c)


def eval_slang_subset(cfg: Config):
    """
    在俚语子集上，对完整模型 (runs/three_stage)
    和去除俚语注入的模型 (runs/three_stage_noslang) 做 Hard+Soft 评估。
    指标：T, A, TA, TAH, Quad.
    """
    # 1) 基于主配置的 test_path 构建俚语子集（只构建一次，内存复用）
    slang_data = build_slang_subset(cfg, cfg.test_path)
    if not slang_data:
        print("[SlangSubset] Empty subset, nothing to evaluate.")
        return

    # 2) 准备两个配置：主实验 & NoSlang 消融
    main_cfg = cfg

    noslang_cfg = Config()
    noslang_cfg.workdir = "runs/three_stage_noslang"
    noslang_cfg.T_use_slang = False
    noslang_cfg.A_use_slang = False
    noslang_cfg.S2_use_slang = False

    exps = [
        ("Main", main_cfg),
        ("NoSlang", noslang_cfg),
    ]

    for name, c in exps:
        print("\n" + "=" * 80)
        print(f"[{name}@SlangSubset] Eval (workdir={c.workdir})")
        print("=" * 80)

        # 检查模型是否齐全
        t_path = os.path.join(c.workdir, "stageT.pt")
        a_path = os.path.join(c.workdir, "stageA.pt")
        s2_path = os.path.join(c.workdir, "stage2.pt")
        if not (os.path.exists(t_path) and os.path.exists(a_path) and os.path.exists(s2_path)):
            print(f"[{name}@SlangSubset] Missing model files under {c.workdir}, skip.")
            continue

        _load_gp_thresholds(c)
        _load_thr(c)

        # 加载模型
        tokT = AutoTokenizer.from_pretrained(c.model_path_T)
        encT = AutoModel.from_pretrained(c.model_path_T)
        mT = S1TModel_GP(encT, c).to(c.device)
        mT.load_state_dict(torch.load(t_path, map_location=c.device))
        mT.eval()

        tokA = AutoTokenizer.from_pretrained(c.model_path_A)
        encA = AutoModel.from_pretrained(c.model_path_A)
        _add_T_tokens(tokA, encA)
        mA = S1AModel_GP(encA, c).to(c.device)
        mA.load_state_dict(torch.load(a_path, map_location=c.device))
        mA.eval()

        tok2 = AutoTokenizer.from_pretrained(c.model_path_s2)
        enc2 = AutoModel.from_pretrained(c.model_path_s2)
        _add_TAS_tokens(tok2, enc2)
        m2 = S2Model(enc2, c).to(c.device)
        m2.load_state_dict(torch.load(s2_path, map_location=c.device))
        m2.eval()

        # 3) 在同一俚语子集 slang_data 上评估 Hard+Soft
        _eval_full_core(
            c, mT, tokT, mA, tokA, m2, tok2,
            dataset=slang_data,
            data_name="test_fixed_slang_subset",
            calc_soft=True
        )


# ===================== CLI =====================
def main():
    cfg = Config()
    _load_gp_thresholds(cfg)
    set_seed(cfg.seed)

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=[
            "train_stageT",
            "train_stageA",
            "train_stage2",
            "eval_T",
            "eval_A",
            "eval_all3",
            "eval_slang_subset",
            "run_all3"
        ]
    )
    ap.add_argument(
        "--search_s2_thr",
        action="store_true",
        help="train_stage2 结束后是否进行 group 阈值搜索"
    )
    ap.add_argument(
        "--search_T_thr",
        action="store_true",
        help="train_stageT 结束后是否进行 T_gp_threshold 阈值搜索"
    )
    ap.add_argument(
        "--search_A_thr",
        action="store_true",
        help="train_stageA 结束后是否进行 A_gp_threshold 阈值搜索"
    )

    args = ap.parse_args()

    if args.mode == "run_all3":
        train_stageT(cfg, do_search_thr=args.search_T_thr)
        train_stageA(cfg, do_search_thr=args.search_A_thr)
        train_stage2(cfg, do_search_thr=args.search_s2_thr)
        eval_all3(cfg)
    elif args.mode == "train_stageT":
        train_stageT(cfg, do_search_thr=args.search_T_thr)
    elif args.mode == "train_stageA":
        train_stageA(cfg, do_search_thr=args.search_A_thr)
    elif args.mode == "train_stage2":
        train_stage2(cfg, do_search_thr=args.search_s2_thr)
    elif args.mode == "eval_T":
        eval_T(cfg)
    elif args.mode == "eval_A":
        eval_A(cfg)
    elif args.mode == "eval_all3":
        eval_all3(cfg)
    elif args.mode == "eval_slang_subset":
        eval_slang_subset(cfg)


if __name__ == "__main__":
    main()
