"""
constrained.py
==============
Logika CONSTRAINED DECODING untuk Eksperimen 3 — tanpa library tambahan
(hanya memakai tokenizer HuggingFace yang sudah ada).

Ide dasarnya:
    Output yang valid hanya ada 4 (lihat schema.CANDIDATE_OUTPUTS). Keempatnya
    di-tokenisasi menjadi deretan token id, lalu disusun menjadi TRIE (pohon prefiks).
    Saat model men-generate token ke-t, hanya token yang masih berada di salah satu
    jalur trie yang boleh dipilih; token lain diberi skor -inf. Setelah satu jalur
    lengkap, satu-satunya token yang boleh adalah EOS (berhenti).

    Di setiap langkah model tetap memilih token dengan skor TERTINGGI-nya sendiri
    (greedy), hanya saja pilihannya dibatasi pada token yang valid. Jadi label akhir
    tetap "keputusan model"; constrained decoding hanya membuang pilihan yang
    keluar dari format.

File ini sengaja TIDAK mengimpor torch, supaya logikanya bisa diuji tanpa GPU.
Bagian yang menyentuh torch (LogitsProcessor) ada di model_utils.py.
"""

from typing import List, Optional, Sequence, Tuple

# Penanda "jalur selesai di node ini" di dalam trie.
END = "<END>"


class TokenTrie:
    """Trie (pohon prefiks) dari beberapa deretan token id."""

    def __init__(self, sequences: Sequence[Sequence[int]]):
        if not sequences:
            raise ValueError("TokenTrie butuh minimal satu deretan token.")
        self.root: dict = {}
        self.max_len = 0
        for seq in sequences:
            if len(seq) == 0:
                raise ValueError("Deretan token kosong tidak boleh masuk trie.")
            node = self.root
            for tok in seq:
                node = node.setdefault(int(tok), {})
            node[END] = True
            self.max_len = max(self.max_len, len(seq))

    def next_tokens(self, prefix: Sequence[int]) -> Tuple[List[int], bool]:
        """
        Token apa saja yang boleh muncul SETELAH `prefix`?

        Mengembalikan (daftar_token_id_yang_boleh, jalur_sudah_lengkap).
        - jalur_sudah_lengkap=True artinya prefix sudah membentuk satu output valid
          utuh, sehingga EOS juga boleh dipilih.
        - Bila prefix keluar dari trie (seharusnya tidak pernah terjadi karena
          token lain sudah diblokir), mengembalikan ([], True) -> paksa berhenti.
        """
        node = self.root
        for tok in prefix:
            node = node.get(int(tok))
            if node is None:
                return [], True
        allowed = [k for k in node.keys() if k != END]
        return allowed, (END in node)


def _ids(encoding) -> List[int]:
    """Ambil list input_ids dari hasil tokenizer (BatchEncoding/dict) atau list."""
    if isinstance(encoding, (list, tuple)):
        return list(encoding)
    return list(encoding["input_ids"])


def candidate_token_ids(
    tokenizer,
    prompt: str,
    prompt_ids: Sequence[int],
    candidates: Sequence[str],
) -> Tuple[List[List[int]], List[str]]:
    """
    Tokenisasi setiap output valid DALAM KONTEKS prompt.

    Kenapa dalam konteks? Tokenizer bisa memecah teks secara berbeda tergantung
    karakter sebelumnya (mis. SentencePiece menambah spasi di awal teks yang
    berdiri sendiri). Karena itu cara utamanya: tokenisasi (prompt + kandidat),
    lalu ambil token SETELAH token prompt. Kalau token prompt ternyata tidak
    menjadi prefiks (tokenizer menggabungkan token di perbatasan), pakai cara
    cadangan: tokenisasi kandidat sendirian.

    Argumen:
        tokenizer  : tokenizer HuggingFace (atau objek lain yang bisa dipanggil
                     tokenizer(text, add_special_tokens=...) dan punya .decode()).
        prompt     : teks prompt lengkap.
        prompt_ids : token id prompt PERSIS seperti yang masuk ke model.generate.
        candidates : daftar string output valid (schema.CANDIDATE_OUTPUTS).

    Mengembalikan:
        (list deretan token per kandidat, list metode yang dipakai per kandidat:
         "in_context" atau "standalone").
    """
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
        # Buang EOS bila tokenizer otomatis menambahkannya di akhir teks.
        while cont and eos_id is not None and cont[-1] == eos_id:
            cont = cont[:-1]
        if tokenizer.decode(cont).strip() != cand:
            raise ValueError(
                f"Tokenisasi kandidat {cand!r} tidak bisa di-decode kembali dengan benar "
                f"(hasil decode: {tokenizer.decode(cont)!r})."
            )
        sequences.append(cont)
        methods.append(method)

    if len({tuple(s) for s in sequences}) != len(sequences):
        raise ValueError("Dua kandidat output menghasilkan deretan token yang sama.")
    return sequences, methods


def allowed_token_ids(trie: TokenTrie, generated: Sequence[int], eos_token_id: int) -> List[int]:
    """
    Daftar token id yang boleh dipilih pada langkah berikutnya, termasuk EOS bila
    satu output valid sudah lengkap. Selalu mengembalikan minimal satu token.
    """
    allowed, complete = trie.next_tokens(generated)
    if complete:
        allowed = allowed + [eos_token_id]
    return allowed if allowed else [eos_token_id]
