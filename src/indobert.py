"""Bagian I (opsional): fine-tuning IndoBERT untuk klasifikasi segmen.

Default DIMATIKAN di notebook (RUN_INDOBERT = False) karena hanya ada CPU. Loop PyTorch sengaja ditulis
manual (tanpa Trainer) supaya mudah dijelaskan: tokenisasi -> batch -> forward -> loss -> backward -> update.
"""
from __future__ import annotations

import time

import numpy as np

MODEL_NAME = "indobenchmark/indobert-base-p1"


def finetune_indobert(train_texts, train_labels, test_texts, labels: list[str], epochs: int = 3,
                      batch_size: int = 16, lr: float = 3e-5, max_len: int = 256, seed: int = 42,
                      save_dir=None):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lab2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id).to(device)

    def encode(texts):
        enc = tok(list(texts), truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    ids, mask = encode(train_texts)
    y = torch.tensor([lab2id[l] for l in train_labels])
    loader = DataLoader(TensorDataset(ids, mask, y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    # bobot kelas seimbang (setara class_weight="balanced"): n / (jumlah_kelas x n_kelas)
    n_kelas = torch.bincount(y, minlength=len(labels)).clamp(min=1).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=(len(y) / (len(labels) * n_kelas)).to(device))

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        total = 0.0
        for b_ids, b_mask, b_y in loader:
            logits = model(input_ids=b_ids.to(device), attention_mask=b_mask.to(device)).logits
            loss = loss_fn(logits, b_y.to(device))
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        print(f"  epoch {ep + 1}/{epochs}  loss={total / len(loader):.4f}")
    waktu_latih = time.perf_counter() - t0

    model.eval()
    t_ids, t_mask = encode(test_texts)
    t1 = time.perf_counter()
    preds = []
    with torch.no_grad():
        for i in range(0, len(t_ids), batch_size):
            logits = model(input_ids=t_ids[i:i + batch_size].to(device),
                           attention_mask=t_mask[i:i + batch_size].to(device)).logits
            preds.extend(logits.argmax(-1).cpu().numpy().tolist())
    waktu_inf = time.perf_counter() - t1
    if save_dir is not None:
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
    y_pred = np.array([labels[i] for i in preds])
    return y_pred, {"waktu_latih_detik": round(waktu_latih, 2),
                    "inferensi_ms_per_sampel": round(1000 * waktu_inf / max(len(test_texts), 1), 2)}
