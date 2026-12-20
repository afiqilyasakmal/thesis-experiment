"""Prompt templates for the classification task."""

from config import LABELS
from llm_inference.schema import format_template, label_to_json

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

_FORMAT_FREE = f"Keluaran label jawaban hanya dapat berupa: {_DAFTAR_LABEL}\n"
_FORMAT_STRUCTURED = (
    f"Keluaran jawaban hanya dapat berupa JSON dengan format {format_template()}, "
    f"dengan <label> hanya dapat berupa: {_DAFTAR_LABEL}\n"
)


def _susun_prompt(format_line: str, text: str, formatted_example: str = None) -> str:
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
    return label


def _format_jawaban_structured(label: str) -> str:
    return label_to_json(label)


def _build_formatted_example(examples: dict, num_examples: int, format_jawaban=_format_jawaban_free) -> str:
    lines = []
    for i in range(num_examples):
        for label in LABELS:
            if i < len(examples.get(label, [])):
                teks_contoh = examples[label][i][0]
                lines.append(f"{len(lines) + 1}. Teks: {teks_contoh}. Jawaban: {format_jawaban(label)}")
    return "\n".join(lines)


def build_zero_shot_prompt(list_inference_input: list) -> str:
    return _susun_prompt(_FORMAT_FREE, list_inference_input[1])


def build_few_shot_prompt(
    list_inference_input: list, examples: dict, num_examples: int
) -> str:
    formatted_example = _build_formatted_example(examples, num_examples, _format_jawaban_free)
    return _susun_prompt(_FORMAT_FREE, list_inference_input[1], formatted_example)


def build_zero_shot_prompt_structured(list_inference_input: list) -> str:
    return _susun_prompt(_FORMAT_STRUCTURED, list_inference_input[1])


def build_few_shot_prompt_structured(
    list_inference_input: list, examples: dict, num_examples: int
) -> str:
    formatted_example = _build_formatted_example(examples, num_examples, _format_jawaban_structured)
    return _susun_prompt(_FORMAT_STRUCTURED, list_inference_input[1], formatted_example)
