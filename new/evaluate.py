# evaluate.py

import json
from sklearn.metrics import precision_score, recall_score, f1_score

def load_quads(path):
    data = json.load(open(path, encoding="utf-8"))
    all_quads = []
    for item in data:
        quads = set()
        for q in item.get("labels", []) if "labels" in item else item.get("quads", []):
            if len(q) == 4:
                quads.add(tuple(q))
        all_quads.append(quads)
    return all_quads

def compute_metrics(preds, golds):
    tp, total_p, total_r = 0, 0, 0
    for p, g in zip(preds, golds):
        tp += len(p & g)
        total_p += len(p)
        total_r += len(g)
    precision = tp / total_p if total_p > 0 else 0
    recall = tp / total_r if total_r > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

def evaluate():
    gold_quads = load_quads("dataset/hate/test_fixed.json")
    pred_quads = load_quads("outputs/pred_quads.json")

    p, r, f1 = compute_metrics(pred_quads, gold_quads)
    print(f"[Quad Eval] Precision: {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")

if __name__ == "__main__":
    evaluate()
