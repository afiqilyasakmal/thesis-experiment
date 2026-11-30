"""
prompts.py
==========
Tempat menyusun TEMPLATE PROMPT untuk LLM.

Ada dua mode prompt (mengikuti skema folder reference/):
    1. ZERO-SHOT : model diminta mengklasifikasi tanpa diberi contoh apa pun.
    2. FEW-SHOT  : model diberi beberapa contoh berlabel sebelum mengerjakan input.

Dan dua format output:
    a. FREE (Eksperimen 1 & 2)      : jawaban teks bebas -> build_zero_shot_prompt,
                                      build_few_shot_prompt. TIDAK DIUBAH (byte-identik
                                      dengan versi sebelumnya) supaya hasil lama tetap
                                      bisa direproduksi.
    b. STRUCTURED (Eksperimen 3)    : jawaban JSON sesuai skema Pydantic
                                      (llm_inference/schema.py) -> build_*_structured.
                                      Bedanya dengan FREE HANYA di (1) baris instruksi
                                      format keluaran dan (2) format "Jawaban:" pada
                                      contoh few-shot. Teks tugas & definisi label sama
                                      persis.

Nama variabel (list_inference_input, formatted_example) sengaja mengikuti konvensi
folder reference/ agar mudah dirujuk silang dengan kode aslinya. Perbedaannya:
reference/ memakai 2 label (pornografi / non_pornografi), sedangkan eksperimen ini
memakai EMPAT label (lihat config.LABELS).
"""

from config import LABELS
from llm_inference.schema import format_template, label_to_json

# ---------------------------------------------------------------------------
# Potongan teks prompt yang DIPAKAI BERSAMA oleh format FREE dan STRUCTURED.
# Catatan: "⁠" (word joiner, tak terlihat) dan spasi setelah "atau tidak."
# memang ada di prompt asli; sengaja dipertahankan agar prompt FREE tetap
# byte-identik dengan yang dipakai pada Eksperimen 1 & 2.
# ---------------------------------------------------------------------------
_TUGAS = (
    "Tugas: Diberikan sebuah teks pada input berikut, tentukan apakah teks tersebut "
    "mengandung unsur pornografi dengan kategori tertentu atau tidak. \n\n"
)

_DAFTAR_LABEL = "'percakapan_porno', 'penyebar_konten_porno', atau 'penjaja_seks', 'non_porno'"

_DEFINISI_LABEL = (
    "⁠'percakapan_porno': Teks berisi obrolan, cerita, atau bahasan seksual namun "
    "tidak menyebarkan konten porno maupun menawarkan layanan seks.\n"
    "⁠'penyebar_konten_porno': Teks yang membagikan atau mempromosikan media (foto, "
    "audio, atau video) pornografi maupun tautan ke suatu halaman web konten pornografi.\n"
    "⁠'penjaja_seks': Teks yang memberikan penawaran layanan seksual baik prostitusi "
    "langsung maupun layanan online seperti layanan video call sex.\n"
    "⁠'non_porno': Teks sama sekali tidak membahas terkait pornografi, baik obrolan "
    "terkait seksual maupun layanan prostitusi.\n"
)

_LARANGAN_PENJELASAN = "Jangan memberikan penjelasan atas jawaban Anda.\n"

# Baris instruksi format keluaran — SATU-SATUNYA baris instruksi yang berbeda.
_FORMAT_FREE = f"Keluaran label jawaban hanya dapat berupa: {_DAFTAR_LABEL}\n"
_FORMAT_STRUCTURED = (
    f"Keluaran jawaban hanya dapat berupa JSON dengan format {format_template()}, "
    f"dengan <label> hanya dapat berupa: {_DAFTAR_LABEL}\n"
)


def _susun_prompt(format_line: str, text: str, formatted_example: str = None) -> str:
    """Rakit prompt lengkap dari potongan-potongan di atas."""
    contoh = f"\nContoh:\n{formatted_example}\n" if formatted_example is not None else ""
    return (
        _TUGAS
        + "Instruksi:\n"
        + format_line
        + _DEFINISI_LABEL
        + _LARANGAN_PENJELASAN
        + contoh
        + "\nGiliran Anda:\nInput:\n"
        + f"- Teks: '{text}'\n\n"
        + "Jawaban:\n"
    )


def _format_jawaban_free(label: str) -> str:
    """Format jawaban contoh few-shot pada mode FREE: label polos."""
    return label


def _format_jawaban_structured(label: str) -> str:
    """Format jawaban contoh few-shot pada mode STRUCTURED: JSON dari skema Pydantic."""
    return label_to_json(label)


def _build_formatted_example(examples: dict, num_examples: int, format_jawaban=_format_jawaban_free) -> str:
    """
    Menyusun blok contoh few-shot (formatted_example) menjadi teks bernomor.

    Contoh disusun selang-seling antar label (label pertama dulu, lalu label kedua,
    dst) agar representasi tiap kelas merata — mirip skema penyelang-selingan yang
    dipakai folder reference/.

    format_jawaban menentukan cara menulis jawaban contoh: label polos (FREE) atau
    JSON (STRUCTURED). Isi & urutan contoh tetap sama untuk kedua mode.
    """
    lines = []
    for i in range(num_examples):
        for label in LABELS:
            # examples[label] adalah list of [teks, label]; ambil contoh ke-i.
            if i < len(examples.get(label, [])):
                teks_contoh = examples[label][i][0]  # index [0] = teks (bukan label)
                lines.append(f"{len(lines) + 1}. Teks: {teks_contoh}. Jawaban: {format_jawaban(label)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# FORMAT FREE (Eksperimen 1 & 2) — jangan diubah.
# ---------------------------------------------------------------------------
def build_zero_shot_prompt(list_inference_input: list) -> str:
    """
    Menyusun prompt ZERO-SHOT untuk satu teks input.

    Argumen:
        list_inference_input : list atribut per record; teks berada di index [1]
                               (mengikuti konvensi reference/).

    Pada zero-shot, model tidak diberi contoh; ia hanya mengandalkan instruksi
    tugas + daftar kategori beserta deskripsinya.
    """
    return _susun_prompt(_FORMAT_FREE, list_inference_input[1])


def build_few_shot_prompt(
    list_inference_input: list, examples: dict, num_examples: int
) -> str:
    """
    Menyusun prompt FEW-SHOT untuk satu teks input.

    Argumen:
        list_inference_input : list atribut per record; teks berada di index [1].
        examples             : dict {label: [[teks, label], ...]} dari tahap get_example.
        num_examples         : jumlah contoh per label yang dipakai.
    """
    formatted_example = _build_formatted_example(examples, num_examples, _format_jawaban_free)
    return _susun_prompt(_FORMAT_FREE, list_inference_input[1], formatted_example)


# ---------------------------------------------------------------------------
# FORMAT STRUCTURED (Eksperimen 3 — Pydantic + constrained decoding).
# ---------------------------------------------------------------------------
def build_zero_shot_prompt_structured(list_inference_input: list) -> str:
    """Sama dengan build_zero_shot_prompt, tetapi meminta jawaban JSON sesuai skema."""
    return _susun_prompt(_FORMAT_STRUCTURED, list_inference_input[1])


def build_few_shot_prompt_structured(
    list_inference_input: list, examples: dict, num_examples: int
) -> str:
    """
    Sama dengan build_few_shot_prompt (contoh & urutan identik), tetapi instruksi
    meminta JSON dan jawaban tiap contoh ditulis sebagai JSON sesuai skema, supaya
    format yang DICONTOHKAN sama dengan format yang DIPAKSA saat decoding.
    """
    formatted_example = _build_formatted_example(examples, num_examples, _format_jawaban_structured)
    return _susun_prompt(_FORMAT_STRUCTURED, list_inference_input[1], formatted_example)
