# model.py

import torch
import torch.nn as nn
from transformers import BertModel
from config import MODEL_PATH

NUM_TAGS = 3  # O, B, I
NUM_GROUPS = 6
NUM_STANCES = 2

class QuadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BertModel.from_pretrained(MODEL_PATH)
        hidden_size = self.encoder.config.hidden_size

        # 两个 token 分类头（Target / Argument）—— 简单线性层
        self.target_classifier = nn.Linear(hidden_size, NUM_TAGS)
        self.argument_classifier = nn.Linear(hidden_size, NUM_TAGS)

        # 群体 & 立场分类头（[CLS]位）
        self.group_classifier = nn.Linear(hidden_size, NUM_GROUPS)
        self.stance_classifier = nn.Linear(hidden_size, NUM_STANCES)

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids, attention_mask, target_tags=None, argument_tags=None, group=None, stance=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, L, H]
        cls_output = last_hidden[:, 0]  # [B, H]

        tgt_logits = self.target_classifier(last_hidden)
        arg_logits = self.argument_classifier(last_hidden)
        group_logits = self.group_classifier(cls_output)
        stance_logits = self.stance_classifier(cls_output)

        loss = 0
        if target_tags is not None:
            loss += self.loss_fn(tgt_logits.view(-1, NUM_TAGS), target_tags.view(-1))
        if argument_tags is not None:
            loss += self.loss_fn(arg_logits.view(-1, NUM_TAGS), argument_tags.view(-1))
        if group is not None:
            loss += self.loss_fn(group_logits, group.view(-1))
        if stance is not None:
            loss += self.loss_fn(stance_logits, stance.view(-1))

        return {
            "loss": loss,
            "target_logits": tgt_logits,
            "argument_logits": arg_logits,
            "group_logits": group_logits,
            "stance_logits": stance_logits
        }
