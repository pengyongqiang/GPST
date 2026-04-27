# train.py

import os
import torch
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm import tqdm
from model import QuadModel
from data_utils import load_json, get_dataloader
from config import *


def compute_token_f1(preds, labels):
    correct = ((preds == labels) & (labels != -100)).sum().item()
    total = (labels != -100).sum().item()
    return correct / total if total > 0 else 0


def train():
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_data = load_json(TRAIN_PATH)
    test_data = load_json(TEST_PATH)

    model = QuadModel().to(DEVICE)
    tokenizer_dataloader = get_dataloader(train_data, batch_size=BATCH_SIZE)
    test_dataloader = get_dataloader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=LR)
    num_training_steps = EPOCHS * len(tokenizer_dataloader)
    scheduler = get_scheduler("linear", optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

    best_f1 = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        loop = tqdm(tokenizer_dataloader, desc=f"Epoch {epoch + 1}")
        for batch in loop:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            output = model(**batch)
            loss = output["loss"]

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch + 1} finished, avg loss = {total_loss / len(tokenizer_dataloader):.4f}")

        # 验证集评估
        f1 = evaluate(model, test_dataloader)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pt"))
            print(f"✓ Best model saved (F1 = {f1:.4f})")


def evaluate(model, dataloader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            output = model(**batch)
            preds = torch.argmax(output["target_logits"], dim=-1)
            labels = batch["target_tags"]
            correct += ((preds == labels) & (labels != -100)).sum().item()
            total += (labels != -100).sum().item()
    f1 = correct / total if total > 0 else 0
    print(f"[Eval] Token-level Target accuracy (proxy): {f1:.4f}")
    return f1
