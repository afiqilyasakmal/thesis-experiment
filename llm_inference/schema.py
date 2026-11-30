"""
schema.py
=========
Skema OUTPUT TERSTRUKTUR (Pydantic) untuk Eksperimen 3.

File ini adalah SATU-SATUNYA sumber kebenaran untuk format jawaban model:
    - prompts.py memakai skema ini untuk menulis instruksi format & contoh few-shot,
    - constrained.py memakai skema ini untuk membangun daftar output yang DIIZINKAN
      saat decoding (constrained decoding),
    - evaluate.py memakai skema ini untuk memvalidasi jawaban model.

Karena ketiganya memakai skema yang sama, format yang DIMINTA di prompt, format
yang DIPAKSA saat decoding, dan format yang DIVALIDASI saat evaluasi dijamin identik.

Bentuk output yang diizinkan (persis, tanpa spasi — hasil model_dump_json Pydantic):
    {"label":"non_porno"}
    {"label":"percakapan_porno"}
    {"label":"penyebar_konten_porno"}
    {"label":"penjaja_seks"}
"""

import json
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from config import LABELS

# Tipe label diturunkan langsung dari config.LABELS, supaya kalau daftar label
# berubah, skema ikut berubah (tidak ada daftar label kedua yang bisa "lupa" diubah).
# Literal[("a", "b")] di runtime setara dengan Literal["a", "b"].
LabelLiteral = Literal[tuple(LABELS)]


class HasilKlasifikasi(BaseModel):
    """Satu jawaban klasifikasi: tepat SATU label dari 4 label yang valid."""

    # extra="forbid": field tambahan (mis. "alasan") dianggap tidak valid.
    model_config = ConfigDict(extra="forbid")

    label: LabelLiteral


# Pengaman: pastikan Literal benar-benar berisi 4 label yang sama dengan config.
assert list(get_args(LabelLiteral)) == list(LABELS), "Skema label tidak sinkron dengan config.LABELS"

# Nama field label di skema (dipakai untuk menulis instruksi format di prompt).
LABEL_FIELD = "label"
assert LABEL_FIELD in HasilKlasifikasi.model_fields


def label_to_json(label: str) -> str:
    """
    Ubah satu label menjadi string JSON kanonik sesuai skema.

    Contoh: "penjaja_seks" -> '{"label":"penjaja_seks"}'
    Label yang tidak valid akan memicu ValidationError (sengaja, agar ketahuan).
    """
    return HasilKlasifikasi(label=label).model_dump_json()


# Semua output yang DIIZINKAN saat constrained decoding (urutan = config.LABELS).
CANDIDATE_OUTPUTS = [label_to_json(label) for label in LABELS]


def format_template() -> str:
    """
    String contoh format untuk instruksi prompt, mis. '{"label":"<label>"}'.
    Dibangun dari skema (bukan diketik manual) agar selalu sama dengan CANDIDATE_OUTPUTS.
    """
    return json.dumps({LABEL_FIELD: "<label>"}, separators=(",", ":"))


def parse_output(raw_answer: str) -> Optional[HasilKlasifikasi]:
    """
    Validasi jawaban mentah model dengan Pydantic.

    Mengembalikan objek HasilKlasifikasi bila valid, atau None bila tidak valid
    (bukan JSON, field salah, atau label di luar 4 label).
    """
    if raw_answer is None:
        return None
    try:
        return HasilKlasifikasi.model_validate_json(raw_answer.strip())
    except ValidationError:
        return None
