# Portions of this file are adapted from TSV (Park et al., "Steer LLM Latents for Hallucination Detection", ICML 2025),
# https://github.com/deeplearning-wisc/tsv, licensed under the Apache License 2.0 (see LICENSE_TSV in this directory).
# Modified for supervised passage-level answer-support classification.

import gc

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import nn

from .common import CONFIG, config_name, save_json, set_seed
from .data import build_prompt, load_splits
from .model import (collate, enable_checkpointing, load_model, load_tokenizer, prototype_logits, prototype_loss,
                    representations, steer, update_prototypes)


def tokenize(tokenizer, examples):
    prompts = [tokenizer(build_prompt(q, d), return_tensors="pt").input_ids for q, d, _, _ in examples]
    return prompts, [label for _, _, label, _ in examples]


@torch.no_grad()
def predict(lm, prompts, prototypes, cls_layer, temperature, pad_id, batch_size):
    device = next(lm.parameters()).device
    lm.eval()
    scores, preds = [], []
    for start in range(0, len(prompts), batch_size):
        ids, mask = collate(prompts[start:start + batch_size], pad_id)
        rep = representations(lm, ids.to(device), mask.to(device), cls_layer)
        probs = torch.softmax(prototype_logits(rep, prototypes, temperature), dim=-1)
        scores.append(probs[:, 1].cpu())
        preds.append(torch.argmax(probs, dim=-1).cpu())
    return torch.cat(scores).numpy(), torch.cat(preds).numpy()


def metrics(labels, scores, preds):
    return {"auroc": float(roc_auc_score(labels, scores)), "accuracy": float(accuracy_score(labels, preds)), "n": len(labels)}


def evaluate(lm, split, prototypes, cls_layer, temperature, pad_id, batch_size):
    scores, preds = predict(lm, split[0], prototypes, cls_layer, temperature, pad_id, batch_size)
    return metrics(split[1], scores, preds)


def train_config(model, setting, inject_layer, cls_layer, seed, out_dir, strength=None, checkpointing=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = config_name(inject_layer, cls_layer, strength)
    csv_cfg, hp = CONFIG["csv"], CONFIG["models"][model]
    strength = csv_cfg["steering_strength"] if strength is None else float(strength)
    temperature, batch_size = csv_cfg["prototype_temperature"], hp["batch_size"]
    device = torch.device("cuda")

    set_seed(seed)
    tokenizer = load_tokenizer(model)
    pad_id = tokenizer.pad_token_id
    splits = load_splits(setting, seed, CONFIG["validation_ratio"])
    data = {key: tokenize(tokenizer, value) for key, value in splits.items()}

    lm = load_model(model)
    hidden_size = lm.config.hidden_size
    vector = nn.Parameter(torch.zeros(1, 1, hidden_size, dtype=torch.float32, device=device))
    steer(lm, vector, strength, inject_layer)
    if checkpointing:
        enable_checkpointing(lm)
    optimizer = torch.optim.AdamW([vector], lr=hp["learning_rate"])
    prototypes = F.normalize(torch.randn(2, hidden_size, dtype=torch.float32, device=device), p=2, dim=1)

    train_prompts, train_labels = data["train"]
    best_auroc, best_epoch, stale, history = -1.0, -1, 0, []
    best_state = (vector.detach().cpu().clone(), prototypes.detach().cpu().clone())
    for epoch in range(1, csv_cfg["max_epochs"] + 1):
        order = torch.randperm(len(train_labels)).tolist()
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            ids, mask = collate([train_prompts[i] for i in idx], pad_id)
            labels = torch.tensor([train_labels[i] for i in idx], dtype=torch.long).to(device)
            rep = representations(lm, ids.to(device), mask.to(device), cls_layer).float()
            onehot = F.one_hot(labels, num_classes=2).float()
            loss = prototype_loss(rep, prototypes, onehot, temperature)
            with torch.no_grad():
                prototypes = update_prototypes(prototypes, rep, onehot, hp["ema"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_([vector], max_norm=csv_cfg["gradient_clip"])
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item() * len(idx)
        val = evaluate(lm, data["val"], prototypes, cls_layer, temperature, pad_id, batch_size)
        history.append({"epoch": epoch, "loss": total / len(order), "val": val})
        print(f"[{model} {setting} {name} seed{seed}] epoch {epoch}: loss {total / len(order):.4f} "
              f"val AUROC {val['auroc']:.4f}", flush=True)
        if val["auroc"] > best_auroc:
            best_auroc, best_epoch, stale = val["auroc"], epoch, 0
            best_state = (vector.detach().cpu().clone(), prototypes.detach().cpu().clone())
        else:
            stale += 1
        if stale >= csv_cfg["patience"]:
            break

    with torch.no_grad():
        vector.copy_(best_state[0].to(device))
    best_prototypes = best_state[1].to(device)
    test = {key[5:] if key != "test" else "all": evaluate(lm, data[key], best_prototypes, cls_layer, temperature, pad_id,
                                                              batch_size)
            for key in data if key.startswith("test")}
    result = {"model": model, "setting": setting, "seed": seed, "inject_layer": inject_layer, "cls_layer": cls_layer,
              "strength": strength, "temperature": temperature, "batch_size": batch_size,
              "learning_rate": hp["learning_rate"], "ema": hp["ema"],
              "split_sizes": {key: len(value[1]) for key, value in data.items()},
              "best_epoch": best_epoch, "val": history[best_epoch - 1]["val"], "test": test, "history": history}
    torch.save({"vector": best_state[0], "prototypes": best_state[1], "inject_layer": inject_layer,
                "cls_layer": cls_layer, "strength": strength, "temperature": temperature, "model": model,
                "setting": setting, "seed": seed, "best_epoch": best_epoch}, out_dir / f"{name}_seed{seed}.pt")
    save_json(result, out_dir / f"{name}_seed{seed}.json")
    del lm, optimizer, vector
    gc.collect()
    torch.cuda.empty_cache()
    return result
