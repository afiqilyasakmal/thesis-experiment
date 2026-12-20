"""Constrained decoding via a token trie (no torch dependency)."""

from typing import List, Optional, Sequence, Tuple

END = "<END>"


class TokenTrie:
    def __init__(self, sequences: Sequence[Sequence[int]]):
        if not sequences:
            raise ValueError("TokenTrie needs at least one sequence.")
        self.root: dict = {}
        self.max_len = 0
        for seq in sequences:
            if len(seq) == 0:
                raise ValueError("Empty sequences are not allowed in the trie.")
            node = self.root
            for tok in seq:
                node = node.setdefault(int(tok), {})
            node[END] = True
            self.max_len = max(self.max_len, len(seq))

    def next_tokens(self, prefix: Sequence[int]) -> Tuple[List[int], bool]:
        node = self.root
        for tok in prefix:
            node = node.get(int(tok))
            if node is None:
                return [], True
        allowed = [k for k in node.keys() if k != END]
        return allowed, (END in node)


def _ids(encoding) -> List[int]:
    if isinstance(encoding, (list, tuple)):
        return list(encoding)
    return list(encoding["input_ids"])


def candidate_token_ids(
    tokenizer,
    prompt: str,
    prompt_ids: Sequence[int],
    candidates: Sequence[str],
) -> Tuple[List[List[int]], List[str]]:
    prompt_ids = list(prompt_ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    sequences: List[List[int]] = []
    methods: List[str] = []
    for cand in candidates:
        full_ids = _ids(tokenizer(prompt + cand, add_special_tokens=True))
        cont: Optional[List[int]] = None
        if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
            cont = full_ids[len(prompt_ids):]
            method = "in_context"
        if cont is None or tokenizer.decode(cont).strip() != cand:
            cont = _ids(tokenizer(cand, add_special_tokens=False))
            method = "standalone"
        while cont and eos_id is not None and cont[-1] == eos_id:
            cont = cont[:-1]
        if tokenizer.decode(cont).strip() != cand:
            raise ValueError(
                f"Could not round-trip candidate {cand!r} "
                f"(decoded: {tokenizer.decode(cont)!r})."
            )
        sequences.append(cont)
        methods.append(method)

    if len({tuple(s) for s in sequences}) != len(sequences):
        raise ValueError("Two candidate outputs produced the same token sequence.")
    return sequences, methods


def allowed_token_ids(trie: TokenTrie, generated: Sequence[int], eos_token_id: int) -> List[int]:
    allowed, complete = trie.next_tokens(generated)
    if complete:
        allowed = allowed + [eos_token_id]
    return allowed if allowed else [eos_token_id]
