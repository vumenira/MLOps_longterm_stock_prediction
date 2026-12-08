import hashlib
from importlib.resources import files
from pathlib import Path
from string import Template

REFUSAL = "The filing excerpts do not cover this."

PROMPTS = (
    "answer_no_retrieval",
    "answer_rag",
    "explain_forecast",
    "judge",
    "generate_questions",
    "agent_system",
)


def prompt_path(name: str) -> Path:
    return Path(
        str(files("mlops_longterm_stock_prediction") / "prompts" / f"{name}.md")
    )


def file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_sha(name: str) -> str:
    return file_sha(prompt_path(name))


def render(name: str, **values) -> str:
    return Template(prompt_path(name).read_text()).substitute(**values)
