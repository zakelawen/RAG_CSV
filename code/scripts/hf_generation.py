from __future__ import annotations
import os
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
LOCAL_GEMMA2B_PATH = "google/gemma-2-2b"
LOCAL_GEMMA9B_PATH = "google/gemma-2-9b"
LOCAL_QWEN3_4B_PATH = "Qwen/Qwen3-4B-Base"
MODEL_REGISTRY = {
    "gemma2b": {
        "hf_name": os.environ.get("GEMMA_MODEL_PATH", LOCAL_GEMMA2B_PATH),
        "csv_run_name": "gemma2b_retrieved",
    },
    "gemma9b": {
        "hf_name": os.environ.get("GEMMA9B_MODEL_PATH", LOCAL_GEMMA9B_PATH),
        "csv_run_name": "gemma9b_retrieved",
    },
    "qwen3_4b": {
        "hf_name": os.environ.get("QWEN3_4B_MODEL_PATH", LOCAL_QWEN3_4B_PATH),
        "csv_run_name": "qwen3_4b_retrieved",
    },
}
DATASETS = ["nq", "triviaqa"]


def build_prompt(question: str, doc_text: str | None) -> str:
    if doc_text is None:
        return f"Question: {question}\nAnswer:"
    return f"Document: {doc_text}\n\nQuestion: {question}\nAnswer:"


def setup_tokenizer(hf_name: str):
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"  Set tokenizer.pad_token = eos_token (id={tokenizer.pad_token_id})")
    else:
        print(f"  tokenizer.pad_token already set: {tokenizer.pad_token!r} "
              f"(id={tokenizer.pad_token_id})")
    return tokenizer


def current_device(model) -> torch.device:
    return next(model.parameters()).device


def clean_prediction(text: str) -> str:
    text = text.strip()
    if "\n" in text:
        text = text.split("\n", 1)[0].strip()
    for marker in ["Question:", "Document:", "Answer:"]:
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    return text.strip()


def format_float_for_name(x: float) -> str:
    return str(x).replace(".", "p").replace("-", "m")


def load_base_model_and_tokenizer(model_name: str):
    hf_name = MODEL_REGISTRY[model_name]["hf_name"]
    print(f"\n=== Loading model: {model_name} ===")
    print(f"  hf_name: {hf_name}")
    if os.path.isabs(str(hf_name)):
        print(f"  local path exists: {os.path.exists(hf_name)}")
        if not os.path.exists(hf_name):
            raise FileNotFoundError(
                f"Local model path does not exist for {model_name}: {hf_name}\n"
                "Set GEMMA_MODEL_PATH / GEMMA9B_MODEL_PATH / QWEN3_4B_MODEL_PATH "
                "to the correct snapshot directory, or edit MODEL_REGISTRY."
            )

    print("  Loading tokenizer …")
    tokenizer = setup_tokenizer(hf_name)

    print("  Loading model …")
    model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    print(f"  hidden_size={model.config.hidden_size}, "
          f"num_layers={model.config.num_hidden_layers}")
    print(f"  first parameter device: {current_device(model)}")

    return model, tokenizer, hf_name


def select_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    if temperature is not None and temperature > 0:
        raise ValueError(
            "This Step11 script is configured for greedy decoding only. "
            "Use --temperature 0.0. Sampling is intentionally disabled."
        )
    return torch.argmax(logits, dim=-1, keepdim=True)


def _tokenize_prompt_for_generation(
    tokenizer,
    prompt: str,
    device: torch.device,
    max_input_length: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.get("attention_mask", torch.ones_like(encoded.input_ids)).to(device)

    if max_input_length is not None and input_ids.size(1) > max_input_length:
        input_ids = input_ids[:, -max_input_length:]
        attention_mask = attention_mask[:, -max_input_length:]

    return input_ids, attention_mask


def _append_attention_token(attention_mask: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [attention_mask, torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=attention_mask.device)],
        dim=1,
    )


@torch.no_grad()
def _init_cached_generation_state(model, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )
    return out.logits[:, -1, :], out.past_key_values, attention_mask


@torch.no_grad()
def _advance_cached_generation_state(
    model,
    next_id: torch.Tensor,
    past_key_values,
    attention_mask: torch.Tensor,
):
    attention_mask = _append_attention_token(attention_mask)
    out = model(
        input_ids=next_id,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )
    return out.logits[:, -1, :], out.past_key_values, attention_mask


@torch.no_grad()
def generate_standard(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    max_input_length: int | None,
    temperature: float,
    top_p: float,
    stop_on_newline: bool,
) -> str:
    device = current_device(model)
    ids, attention_mask = _tokenize_prompt_for_generation(
        tokenizer, prompt, device, max_input_length
    )

    logits, past, attention_mask = _init_cached_generation_state(
        model, ids, attention_mask
    )

    generated = []
    eos_id = tokenizer.eos_token_id

    for step_idx in range(max_new_tokens):
        next_id = select_next_token(logits, temperature, top_p)

        token_id = int(next_id.item())
        if eos_id is not None and token_id == eos_id:
            break

        generated.append(token_id)

        if stop_on_newline:
            text = tokenizer.decode(generated, skip_special_tokens=True)
            if "\n" in text:
                break

        if step_idx == max_new_tokens - 1:
            break

        logits, past, attention_mask = _advance_cached_generation_state(
            model, next_id, past, attention_mask
        )

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return clean_prediction(text)
