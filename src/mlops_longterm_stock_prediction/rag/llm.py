import time
from dataclasses import dataclass

import openai

RETRYABLE = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    attempts: int


def make_client(base_url: str | None = None) -> openai.OpenAI:
    from databricks.sdk import WorkspaceClient

    workspace = WorkspaceClient()
    token = workspace.config.authenticate()["Authorization"].split(" ", 1)[1]
    return openai.OpenAI(
        base_url=base_url or f"{workspace.config.host}/serving-endpoints",
        api_key=token,
    )


# Latency is measured on the successful attempt only, so a retry wait does not
# count as model latency; the number of attempts is kept next to it.
def chat(
    client,
    prompt: str,
    model: str,
    llm_config: dict,
    sleep=time.sleep,
) -> LLMResponse:
    max_retries = llm_config["max_retries"]
    for attempt in range(1, max_retries + 2):
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=llm_config["temperature"],
                max_tokens=llm_config["max_tokens"],
            )
        except RETRYABLE:
            if attempt > max_retries:
                raise
            sleep(2**attempt)
            continue
        latency = time.perf_counter() - started
        return LLMResponse(
            text=response.choices[0].message.content or "",
            model=model,
            model_id=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            latency_s=latency,
            attempts=attempt,
        )
    raise AssertionError("unreachable")
