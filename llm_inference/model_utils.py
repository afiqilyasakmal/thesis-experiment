"""Model loading and generation utilities."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from llm_inference.constrained import TokenTrie, allowed_token_ids, candidate_token_ids
from llm_inference.schema import CANDIDATE_OUTPUTS
from trace import trace_input, trace_output, trace_running, trace_start


def load_model_tokenizer(model_name, hf_token="", device="cuda", dtype="bfloat16"):
    trace_start("model_utils", "load_model_tokenizer")
    trace_input(f"model_name={model_name}, device={device}, dtype={dtype}")
    trace_running()

    if hf_token:
        from huggingface_hub import login

        login(token=hf_token)

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype, torch.bfloat16)

    cuda_available = torch.cuda.is_available()
    num_gpus = torch.cuda.device_count() if cuda_available else 0

    if device.startswith("cuda") and not cuda_available:
        print("[WARNING] CUDA not available, falling back to CPU.")
        device = "cpu"

    use_device_map_auto = device.startswith("cuda") and num_gpus > 1

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token or None)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        token=hf_token or None,
        device_map="balanced" if use_device_map_auto else None,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if not use_device_map_auto:
        model = model.to(device)

    model.eval()

    trace_output("model & tokenizer ready")
    return model, tokenizer


def generate_answer(
    prompt, tokenizer, model, device, max_new_tokens=15, return_scores=False
):
    inputs = tokenizer([prompt], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs.sequences[:, input_length:]

    answer = tokenizer.batch_decode(generated_tokens)[0]

    if not return_scores:
        return answer

    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )

    subtokens = []
    scores = []
    for tok, score in zip(generated_tokens[0], transition_scores[0]):
        subtokens.append(tokenizer.decode(tok))
        raw = score.detach().cpu().numpy() if device.startswith("cuda") else score.detach().numpy()
        scores.append(float(np.exp(raw)))

    return answer, subtokens, scores


class TrieConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, trie, prompt_length, eos_token_id):
        self.trie = trie
        self.prompt_length = prompt_length
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids, scores):
        generated = input_ids[0, self.prompt_length:].tolist()
        allowed = allowed_token_ids(self.trie, generated, self.eos_token_id)
        mask = torch.full_like(scores, float("-inf"))
        mask[:, allowed] = 0.0
        return scores + mask


def generate_answer_structured(prompt, tokenizer, model, device, return_scores=False):
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    prompt_ids = inputs.input_ids[0].tolist()
    prompt_length = len(prompt_ids)

    eos_token_id = tokenizer.eos_token_id
    sequences, _ = candidate_token_ids(tokenizer, prompt, prompt_ids, CANDIDATE_OUTPUTS)
    trie = TokenTrie(sequences)
    processor = TrieConstrainedLogitsProcessor(trie, prompt_length, eos_token_id)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=trie.max_len + 1,
            do_sample=False,
            logits_processor=LogitsProcessorList([processor]),
            eos_token_id=eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    generated_tokens = outputs.sequences[:, prompt_length:]
    answer = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()

    if not return_scores:
        return answer

    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )
    subtokens, scores = [], []
    for tok, score in zip(generated_tokens[0], transition_scores[0]):
        subtokens.append(tokenizer.decode(tok))
        scores.append(float(np.exp(score.detach().float().cpu().numpy())))
    return answer, subtokens, scores
