# inference.py

import torch
from transformers import BertTokenizerFast
from model import QuadModel
from config import *
from data_utils import load_json, GROUP_LABELS, STANCE_LABELS

def extract_spans(tags, offset_mapping):
    spans = []
    current = []
    for i, tag in enumerate(tags):
        if tag == 1:  # B
            if current:
                spans.append(current)
            current = [i]
        elif tag == 2 and current:
            current.append(i)
        else:
            if current:
                spans.append(current)
                current = []
    if current:
        spans.append(current)

    return spans

def decode_span(span, offset_mapping, text):
    start = offset_mapping[span[0]][0]
    end = offset_mapping[span[-1]][1]
    return text[start:end]

def infer():
    model = QuadModel().to(DEVICE)
    model.load_state_dict(torch.load("outputs/best_model.pt"))
    model.eval()

    tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
    test_data = load_json(TEST_PATH)

    results = []
    for sample in test_data:
        text = sample["content"]
        enc = tokenizer(text, return_offsets_mapping=True, max_length=MAX_LEN, padding="max_length", truncation=True, return_tensors="pt")
        offset_mapping = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(DEVICE) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)
            target_preds = torch.argmax(out["target_logits"], dim=-1)[0].cpu().tolist()
            arg_preds = torch.argmax(out["argument_logits"], dim=-1)[0].cpu().tolist()
            group_pred = torch.argmax(out["group_logits"], dim=-1).item()
            stance_pred = torch.argmax(out["stance_logits"], dim=-1).item()

        tgt_spans = extract_spans(target_preds, offset_mapping)
        arg_spans = extract_spans(arg_preds, offset_mapping)

        tgt_texts = [decode_span(s, offset_mapping, text) for s in tgt_spans]
        arg_texts = [decode_span(s, offset_mapping, text) for s in arg_spans]

        quads = []
        for t in tgt_texts:
            for a in arg_texts:
                quads.append([t, a, STANCE_LABELS[stance_pred], GROUP_LABELS[group_pred]])

        results.append({
            "text": text,
            "quads": quads
        })

    # 保存结果
    import json
    with open("outputs/pred_quads.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("✓ 推理完成，结果保存到 outputs/pred_quads.json")

if __name__ == "__main__":
    infer()
