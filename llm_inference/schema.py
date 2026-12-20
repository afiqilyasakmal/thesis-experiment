"""Pydantic schema for structured output."""

import json
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from config import LABELS

LabelLiteral = Literal[tuple(LABELS)]


class HasilKlasifikasi(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: LabelLiteral


assert list(get_args(LabelLiteral)) == list(LABELS), "Schema labels out of sync with config.LABELS"

LABEL_FIELD = "label"
assert LABEL_FIELD in HasilKlasifikasi.model_fields


def label_to_json(label: str) -> str:
    return HasilKlasifikasi(label=label).model_dump_json()


CANDIDATE_OUTPUTS = [label_to_json(label) for label in LABELS]


def format_template() -> str:
    return json.dumps({LABEL_FIELD: "<label>"}, separators=(",", ":"))


def parse_output(raw_answer: str) -> Optional[HasilKlasifikasi]:
    if raw_answer is None:
        return None
    try:
        return HasilKlasifikasi.model_validate_json(raw_answer.strip())
    except ValidationError:
        return None
