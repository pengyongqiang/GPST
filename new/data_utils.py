# data_utils.py

import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast
from config import MODEL_PATH, MAX_LEN

GROUP_LABELS = ["Gender", "Racism", "Region", "LGBTQ", "Others", "non-hate"]
STANCE_LABELS = ["non-hate", "hate"]

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def find_span(text, span):
    """Finds (start, end) index of span in text."""
    try:
        start = text.index(span)
        return start, start + len(span)
    except:
        return -1, -1

class QuadDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = self.encode_data()

    def encode_data(self):
        samples = []
        for item in self.data:
            text = item["content"]
            quads = item.get("labels", [])
            encoded = self.tokenizer(text, max_length=self.max_len, padding="max_length", truncation=True, return_offsets_mapping=True)
            offset_mapping = encoded["offset_mapping"]
            tokens = encoded["input_ids"]

            target_tags = ["O"] * len(tokens)
            argument_tags = ["O"] * len(tokens)
            group_ids = []
            stance_ids = []

            for quad in quads:
                t, a, h, g = quad
                t_start, t_end = find_span(text, t)
                a_start, a_end = find_span(text, a)
                if t_start == -1 or a_start == -1:
                    continue

                for i, (s, e) in enumerate(offset_mapping):
                    if s == t_start:
                        target_tags[i] = "B-TGT"
                    elif s > t_start and e <= t_end:
                        target_tags[i] = "I-TGT"
                    if s == a_start:
                        argument_tags[i] = "B-ARG"
                    elif s > a_start and e <= a_end:
                        argument_tags[i] = "I-ARG"

                group_ids.append(GROUP_LABELS.index(g) if g in GROUP_LABELS else GROUP_LABELS.index("Others"))
                stance_ids.append(STANCE_LABELS.index(h))

            samples.append({
                "input_ids": tokens,
                "attention_mask": encoded["attention_mask"],
                "target_tags": target_tags,
                "argument_tags": argument_tags,
                "group": group_ids[0] if group_ids else 5,
                "stance": stance_ids[0] if stance_ids else 0,
            })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            k: torch.tensor(v) if isinstance(v, list) else torch.tensor([v])
            for k, v in sample.items()
        }

def get_dataloader(data, batch_size=8, shuffle=True):
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
    dataset = QuadDataset(data, tokenizer)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
