# Portions of this file are adapted from TSV (Park et al., "Steer LLM Latents for Hallucination Detection", ICML 2025),
# https://github.com/deeplearning-wisc/tsv, licensed under the Apache License 2.0 (see LICENSE_TSV in this directory).
# Modified for supervised passage-level answer-support classification.

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import model_source

TENSOR_LAYERS = {"Qwen3DecoderLayer", "Qwen3MoeDecoderLayer"}


class SteeredLayer(nn.Module):
    def __init__(self, layer, vector, strength):
        super().__init__()
        self.layer = layer
        self.vector = vector
        self.strength = strength
        self.returns_tensor = type(layer).__name__ in TENSOR_LAYERS
        if hasattr(layer, "attention_type"):
            self.attention_type = layer.attention_type

    def shift(self, hidden):
        v = self.strength * self.vector.to(device=hidden.device, dtype=hidden.dtype)
        return hidden + v.expand(-1, hidden.shape[1], -1)

    def forward(self, *args, **kwargs):
        out = self.layer(*args, **kwargs)
        if self.returns_tensor:
            return self.shift(out)
        if isinstance(out, tuple):
            return (self.shift(out[0]),) + out[1:]
        if isinstance(out, list):
            out[0] = self.shift(out[0])
            return out
        return self.shift(out)


def find_layers(module, path=""):
    best_path, best_len = path, 0
    for name, child in module.named_children():
        child_path = f"{path}.{name}" if path else name
        if isinstance(child, nn.ModuleList) and len(child) > best_len:
            best_len, best_path = len(child), child_path
        sub_path, sub_len = find_layers(child, child_path)
        if sub_len > best_len:
            best_len, best_path = sub_len, sub_path
    return best_path, best_len


def decoder_layers(model):
    obj = model
    for attr in find_layers(model)[0].split("."):
        obj = getattr(obj, attr)
    return obj


def steer(model, vector, strength, inject_layer):
    layers = decoder_layers(model)
    layers[inject_layer] = SteeredLayer(layers[inject_layer], vector, strength)


def enable_checkpointing(model):
    model.config.use_cache = False
    for layer in decoder_layers(model):
        forward = layer.forward

        def wrapped(*args, _forward=forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
            return _forward(*args, **kwargs)

        layer.forward = wrapped


def load_tokenizer(model):
    name, kwargs = model_source(model)
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model):
    name, kwargs = model_source(model)
    lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True, **kwargs)
    for param in lm.parameters():
        param.requires_grad = False
    lm.eval()
    return lm


def collate(prompts, pad_id):
    length = max(p.size(1) for p in prompts)
    ids = torch.full((len(prompts), length), pad_id, dtype=prompts[0].dtype)
    mask = torch.zeros(len(prompts), length, dtype=torch.long)
    for i, prompt in enumerate(prompts):
        ids[i, :prompt.size(1)] = prompt.squeeze(0)
        mask[i, :prompt.size(1)] = 1
    return ids, mask


def last_token(hidden, mask):
    lengths = mask.to(hidden.device).sum(dim=1).long()
    return hidden[torch.arange(hidden.size(0), device=hidden.device), lengths - 1]


def representations(lm, ids, mask, cls_layer):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = lm.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hidden = out.hidden_states[-1] if cls_layer == -1 else out.hidden_states[cls_layer + 1]
        return last_token(hidden, mask).to(mask.device)


def prototype_logits(rep, prototypes, temperature):
    rep = F.normalize(rep.float(), p=2, dim=-1)
    prototypes = F.normalize(prototypes.float().to(rep.device), p=2, dim=-1)
    return torch.matmul(rep, prototypes.T) / temperature


def prototype_loss(rep, prototypes, onehot, temperature):
    probs = F.softmax(prototype_logits(rep, prototypes, temperature), dim=-1)
    return -torch.sum(onehot * torch.log(probs + 1e-8)) / onehot.shape[0]


def update_prototypes(prototypes, rep, onehot, decay):
    rep = F.normalize(rep.float(), p=2, dim=1)
    prototypes = F.normalize(prototypes.float(), p=2, dim=1)
    hard = torch.zeros_like(onehot, dtype=torch.float32)
    hard[torch.arange(onehot.size(0)), torch.argmax(onehot, dim=1)] = 1
    batch_mean = torch.matmul(hard.T, rep) / (hard.sum(dim=0).unsqueeze(1) + 1e-8)
    return F.normalize(decay * prototypes + (1 - decay) * batch_mean, p=2, dim=-1)


def load_scorer(model, checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = load_tokenizer(model)
    lm = load_model(model)
    vector = nn.Parameter(ckpt["vector"].float(), requires_grad=False)
    steer(lm, vector, float(ckpt["strength"]), int(ckpt["inject_layer"]))
    return lm, tokenizer, ckpt
