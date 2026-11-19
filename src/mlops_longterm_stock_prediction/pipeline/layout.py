from pathlib import Path

SOURCES = ("prices", "filings")


def bronze_dir(raw_dir: str, source: str, batch_start: str) -> Path:
    return Path(raw_dir) / source / f"batch_start={batch_start}"


def staging_dir(raw_dir: str, source: str, batch_start: str) -> Path:
    return Path(raw_dir) / "_staging" / source / f"batch_start={batch_start}"
