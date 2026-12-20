"""Central configuration for the experiment."""

LABELS = [
    "non_porno",
    "percakapan_porno",
    "penyebar_konten_porno",
    "penjaja_seks",
]

LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

TRAIN_FILE = "dataset/train.csv"
TEST_FILE = "dataset/test.csv"
OUTPUT_DIR = "output"

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DEVICE = "cuda"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_MAX_NEW_TOKENS = 15
DEFAULT_NUM_EXAMPLES = 5

MODEL_LIST = [
    "mistralai/Mistral-7B-Instruct-v0.3",
    "meta-llama/Llama-3.1-8B-Instruct",
    "deepseek-ai/deepseek-llm-7b-chat",
    "Qwen/Qwen2.5-7B-Instruct",
    "GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct",
]
