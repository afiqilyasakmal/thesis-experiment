"""Simple step-by-step execution trace helper."""


def _truncate(value, limit: int = 90) -> str:
    s = str(value)
    if len(s) <= limit:
        return s
    return s[:limit] + "…"


def trace_start(file_name: str, func_name: str) -> None:
    print(f"\nRunning {file_name}.py function {func_name}")


def trace_input(example) -> None:
    print(f"Input example: {_truncate(example)}")


def trace_running() -> None:
    print("Running..")


def trace_output(example) -> None:
    print(f"Output example: {_truncate(example)}")
