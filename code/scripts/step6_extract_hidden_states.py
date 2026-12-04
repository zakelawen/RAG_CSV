import os
import json
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_REGISTRY = {
    "gemma2b": {
        "hf_name": os.environ.get(
            "GEMMA_MODEL_PATH",
            "google/gemma-2-2b",
        ),
        "save_key": "gemma2b",
    },
    "gemma9b": {
        "hf_name": os.environ.get(
            "GEMMA9B_MODEL_PATH",
            "google/gemma-2-9b",
        ),
        "save_key": "gemma9b",
    },
    "qwen3_4b": {
        "hf_name": os.environ.get(
            "QWEN3_4B_MODEL_PATH",
            "Qwen/Qwen3-4B-Base",
        ),
        "save_key": "qwen3_4b",
    },
}


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT.parent / "data"
FINAL_DIR = DATA_DIR / "controlled"
HIDDEN_DIR = DATA_DIR / "hidden_states"


def extract_doc_text(doc) -> str:
    if isinstance(doc, dict):
        title = str(doc.get("title", "")).strip()
        text = str(doc.get("text", "")).strip()
        if title:
            return f"Title: {title}\nText: {text}"
        return text
    return str(doc).strip()


def build_prompt(question: str, document: str) -> str:
    return (
        f"Document: {document}\n\n"
        f"Question: {question}\n"
        f"Answer:"
    )


def load_split(split: str) -> list[dict]:
    path = FINAL_DIR / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"Cannot find {path}. Run step1-5 first.")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples from {path}")
    return data


def prepare_inputs(data: list[dict]) -> tuple[list[str], list[str], list[str], list[str]]:
    prompts = []
    labels = []
    dataset_sources = []
    questions = []

    for item in data:
        q = item["question"]
        source = item.get("source_dataset", "unknown")

        prompts.append(build_prompt(q, extract_doc_text(item["relevant_doc"])))
        labels.append("relevant")
        dataset_sources.append(source)
        questions.append(q)

        prompts.append(build_prompt(q, extract_doc_text(item["distracting_doc"])))
        labels.append("distracting")
        dataset_sources.append(source)
        questions.append(q)

    return prompts, labels, dataset_sources, questions


def check_truncation(tokenizer, prompts: list[str], max_length: int) -> int:
    lengths = []
    truncated_count = 0

    for p in prompts:
        token_ids = tokenizer.encode(p, add_special_tokens=True)
        lengths.append(len(token_ids))
        if len(token_ids) > max_length:
            truncated_count += 1

    lengths_tensor = torch.tensor(lengths, dtype=torch.float)
    print(f"\n  Token length statistics ({len(prompts)} prompts):")
    print(f"    min={int(lengths_tensor.min())}, "
          f"max={int(lengths_tensor.max())}, "
          f"mean={lengths_tensor.mean():.1f}, "
          f"median={lengths_tensor.median():.1f}")
    print(f"    Prompts exceeding max_length ({max_length}): "
          f"{truncated_count} / {len(prompts)} "
          f"({100*truncated_count/len(prompts):.1f}%)")

    if truncated_count > 0:
        pct = truncated_count / len(prompts)
        if pct > 0.05:
            raise RuntimeError(
                f"{truncated_count} prompts ({pct*100:.1f}%) exceed max_length={max_length}. "
                f"This is too many — increase --max_length or check your data. "
                f"Max observed length: {int(lengths_tensor.max())} tokens."
            )
        else:
            print(f"    ⚠ WARNING: {truncated_count} prompts will be truncated. "
                  f"These samples' last-token hidden states may not be meaningful. "
                  f"Consider increasing --max_length.")

    return truncated_count


@torch.no_grad()
def extract_hidden_states(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int = 4,
    max_length: int = 1024,
) -> torch.Tensor:
    device = next(model.parameters()).device
    all_hidden = []

    for start in tqdm(range(0, len(prompts), batch_size), desc="Extracting"):
        batch_texts = prompts[start : start + batch_size]

        encodings = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states

        layer_reps = []
        for layer_h in hidden_states:
            selected = layer_h[:, -1, :]
            layer_reps.append(selected)

        stacked = torch.stack(layer_reps, dim=1)
        all_hidden.append(stacked.cpu().float())

    return torch.cat(all_hidden, dim=0)


@torch.no_grad()
def _run_padding_sanity_check(model, tokenizer, max_length: int):
    print("\n  Running left-padding sanity check …")

    device = next(model.parameters()).device

    short_prompt = "Document: The sky is blue.\n\nQuestion: What color is the sky?\nAnswer:"
    long_prompt = (
        "Document: The Great Wall of China is a series of fortifications "
        "that were built across the historical northern borders of ancient "
        "Chinese states and Imperial China.\n\n"
        "Question: What is the Great Wall of China?\nAnswer:"
    )

    def _forward_single(text):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        reps = [h[:, -1, :].cpu().float() for h in out.hidden_states]
        return torch.cat(reps, dim=0)

    def _forward_batch(texts):
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        reps_per_sample = []
        for sample_idx in range(len(texts)):
            reps = [h[sample_idx, -1, :].cpu().float() for h in out.hidden_states]
            reps_per_sample.append(torch.stack(reps, dim=0))
        return reps_per_sample

    single_short = _forward_single(short_prompt)
    single_long = _forward_single(long_prompt)

    batched = _forward_batch([short_prompt, long_prompt])
    batch_short = batched[0]
    batch_long = batched[1]

    cos_short = torch.nn.functional.cosine_similarity(single_short, batch_short, dim=1)
    cos_long = torch.nn.functional.cosine_similarity(single_long, batch_long, dim=1)

    min_cos_short = cos_short.min().item()
    min_cos_long = cos_long.min().item()

    print(f"    Short prompt: min cosine similarity = {min_cos_short:.6f} "
          f"(across {len(cos_short)} layers)")
    print(f"    Long prompt:  min cosine similarity = {min_cos_long:.6f} "
          f"(across {len(cos_long)} layers)")

    threshold = 0.9999
    if min_cos_short < threshold or min_cos_long < threshold:
        raise RuntimeError(
            f"Left-padding sanity check FAILED.\n"
            f"  Short prompt min cosine: {min_cos_short:.6f}\n"
            f"  Long prompt min cosine:  {min_cos_long:.6f}\n"
            f"  Threshold: {threshold}\n"
            f"This model may not correctly handle left-padding with attention_mask. "
            f"Consider switching to right-padding with explicit last-token indexing."
        )

    print("    ✓ Left-padding sanity check passed.")


def process_model(model_key: str, batch_size: int, max_length: int):
    info = MODEL_REGISTRY[model_key]
    hf_name = info["hf_name"]
    save_key = info["save_key"]
    save_dir = HIDDEN_DIR / save_key
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Processing model: {model_key}  ({hf_name})")
    print(f"{'='*60}")

    print("Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        print(f"  Added dedicated [PAD] token (id={tokenizer.pad_token_id})")

    tokenizer.padding_side = "left"

    print("Loading model …")
    model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    model.resize_token_embeddings(len(tokenizer))
    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    print(f"  num_transformer_layers={num_layers}, hidden_dim={hidden_dim}")
    print(f"  output.hidden_states will have {num_layers + 1} entries "
          f"(index 0=embedding, 1..{num_layers}=transformer layers)")

    _run_padding_sanity_check(model, tokenizer, max_length)

    for split in ("train", "eval"):
        out_path = save_dir / f"{split}_hidden_states.pt"
        if out_path.exists():
            print(f"\n  [skip] {out_path} already exists.")
            continue

        data = load_split(split)
        prompts, labels, sources, questions = prepare_inputs(data)
        print(f"  Split={split}: {len(data)} samples → {len(prompts)} forward passes")

        check_truncation(tokenizer, prompts, max_length)

        hidden_states = extract_hidden_states(
            model, tokenizer, prompts,
            batch_size=batch_size,
            max_length=max_length,
        )
        print(f"  Hidden states shape: {hidden_states.shape}")

        assert hidden_states.shape[0] == len(prompts), \
            f"Sample count mismatch: {hidden_states.shape[0]} vs {len(prompts)}"
        assert hidden_states.shape[1] == num_layers + 1, \
            f"Layer count mismatch: {hidden_states.shape[1]} vs {num_layers + 1}"
        assert hidden_states.shape[2] == hidden_dim, \
            f"Hidden dim mismatch: {hidden_states.shape[2]} vs {hidden_dim}"

        payload = {
            "hidden_states": hidden_states,
            "labels": labels,
            "dataset_source": sources,
            "questions": questions,
        }
        torch.save(payload, out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  Saved → {out_path}  ({size_mb:.0f} MB)")

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Step 6: Extract hidden states")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=list(MODEL_REGISTRY.keys()) + ["all"],
        help="Which model to process (default: all)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help=(
            "Batch size for forward pass. Tune by GPU memory: "
            "Gemma-2-2B (~4GB) ~16-32 on a 24GB GPU; "
            "Qwen3-4B (~8GB) ~4-8 on a 24GB GPU; "
            "Gemma-2-9B (~18GB) ~1-2 on a 24GB GPU. "
            "Reduce if OOM."
        ),
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help=(
            "Max token length. Prompts exceeding this will cause an error "
            "if >5%% are affected, or a warning otherwise."
        ),
    )
    args = parser.parse_args()

    models = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    for m in models:
        process_model(m, batch_size=args.batch_size, max_length=args.max_length)

    print("\nDone.")


if __name__ == "__main__":
    main()