from pathlib import Path


def initialize_log(filepath: str | Path) -> Path:
    """Create or truncate a Markdown trace file and its parent directories."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("", encoding="utf-8")
    return filepath


def write_to_log(
    filepath: str | Path,
    role: str,
    text,
    index: int | str | None = None,
) -> None:
    """Append one labeled Markdown section to a trace file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    heading = f"## {role}"
    if index is not None and index != "":
        heading += f" {index}"

    with filepath.open(mode="a", encoding="utf-8") as log_file:
        log_file.write(f"{heading}\n")
        log_file.write(f"{text}\n\n")
