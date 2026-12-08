import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mlops_longterm_stock_prediction.agent import trace as tr
from mlops_longterm_stock_prediction.agent.config import agent_config_sha
from mlops_longterm_stock_prediction.agent.tools import Tools, tool_schemas
from mlops_longterm_stock_prediction.rag.llm import RETRYABLE
from mlops_longterm_stock_prediction.rag.prompts import prompt_path, prompt_sha

FINAL = "final_answer"
STATUSES = ("answered", "cannot_answer", "refused")
STOP_REASONS = (*STATUSES, "budget_exhausted", "repeated_call", "error")
NUDGE = (
    "Call final_answer with status, answer and cited_chunks to end the run; "
    "do not reply in plain text."
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None
    raw_arguments: str


@dataclass
class Turn:
    content: str
    tool_calls: list[ToolCall]
    tokens_in: int
    tokens_out: int
    latency_s: float
    attempts: int = 1


class NativeToolCalling:
    """The tool-calling adapter: OpenAI-style `tools=` on the Databricks FM API.
    A prompt-based JSON adapter would implement the same three methods."""

    def __init__(
        self,
        client,
        model: str,
        temperature: float,
        max_tokens: int,
        max_retries: int,
        sleep=time.sleep,
    ):
        self.client, self.model = client, model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.max_retries, self.sleep = max_retries, sleep

    def turn(self, messages: list[dict], tools: list[dict]) -> Turn:
        for attempt in range(1, self.max_retries + 2):
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except RETRYABLE:
                if attempt > self.max_retries:
                    raise
                self.sleep(2**attempt)
                continue
            message = response.choices[0].message
            return Turn(
                content=message.content or "",
                tool_calls=[_parse_call(c) for c in message.tool_calls or []],
                tokens_in=response.usage.prompt_tokens,
                tokens_out=response.usage.completion_tokens,
                latency_s=time.perf_counter() - started,
                attempts=attempt,
            )
        raise AssertionError("unreachable")

    def assistant_message(self, turn: Turn) -> dict:
        message = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments},
                }
                for call in turn.tool_calls
            ]
        return message

    def tool_message(self, call: ToolCall, content: dict) -> dict:
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(content, default=str),
        }


def _parse_call(call) -> ToolCall:
    raw = call.function.arguments or "{}"
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        arguments = None
    return ToolCall(call.id, call.function.name, arguments, raw)


def call_key(name: str, arguments: dict) -> tuple[str, str]:
    return name, json.dumps(arguments, sort_keys=True, separators=(",", ":"))


def validate_final(arguments: dict | None) -> tuple[dict | None, str]:
    if arguments is None:
        return None, "arguments are not a JSON object"
    status = arguments.get("status")
    if status not in STATUSES:
        return None, f"status must be one of {', '.join(STATUSES)}, got {status!r}"
    answer = arguments.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "answer must be a non-empty string"
    cited = arguments.get("cited_chunks") or []
    if not isinstance(cited, list) or not all(isinstance(c, str) for c in cited):
        return None, "cited_chunks must be a list of chunk ids"
    return {"status": status, "answer": answer, "cited_chunks": cited}, ""


@dataclass
class RunState:
    started: float = field(default_factory=time.perf_counter)
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    nudged: bool = False
    repeats: int = 0
    done: dict = field(default_factory=dict)
    retrieved: set = field(default_factory=set)
    last_error: dict | None = None


class Agent:
    def __init__(
        self,
        config: dict,
        llm,
        tools: Tools,
        prices: dict,
        system_prompt: str | None = None,
    ):
        self.config, self.llm, self.tools, self.prices = config, llm, tools, prices
        self.allowlist = set(config["allowlist"])
        self.schemas = tool_schemas([*config["allowlist"], FINAL])
        self.system_prompt = system_prompt or prompt_path("agent_system").read_text()

    def run(self, task: str, record: Callable[[dict], None]) -> dict:
        state = RunState()

        def stop(reason: str, final=None, unknown=(), message=None) -> dict:
            event = tr.stop_event(
                reason,
                final,
                sorted(unknown),
                state.steps,
                state.tokens_in,
                state.tokens_out,
                time.perf_counter() - state.started,
                state.cost,
                state.last_error,
                message,
            )
            record(event)
            return event

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        try:
            for step in range(1, self.config["max_steps"] + 1):
                outcome = self._step(step, messages, state, record, stop)
                if outcome is not None:
                    return outcome
        except KeyboardInterrupt:
            stop("error", message="interrupted by the user")
            raise
        return stop(
            "budget_exhausted",
            message=f"budget of {self.config['max_steps']} LLM turns spent "
            "without a final answer",
        )

    def _step(self, step, messages, state: RunState, record, stop) -> dict | None:
        try:
            turn = self.llm.turn(messages, self.schemas)
        except Exception as failure:  # noqa: BLE001 - provider failure after retries
            return stop("error", message=f"LLM call failed: {failure}")
        state.steps = step
        state.tokens_in += turn.tokens_in
        state.tokens_out += turn.tokens_out
        event = tr.llm_event(
            step,
            turn.tokens_in,
            turn.tokens_out,
            turn.latency_s,
            self.prices,
            [
                {"name": c.name, "arguments": c.arguments or c.raw_arguments}
                for c in turn.tool_calls
            ],
            turn.content,
            turn.attempts,
        )
        state.cost += event["cost_usd"]
        record(event)
        messages.append(self.llm.assistant_message(turn))

        if not turn.tool_calls:
            return self._nudge(
                step,
                "plain text instead of final_answer",
                messages,
                state,
                record,
                stop,
            )

        # The allowlist: a name outside it ends the run before anything executes.
        blocked = [
            c
            for c in turn.tool_calls
            if c.name not in self.allowlist and c.name != FINAL
        ]
        if blocked:
            for call in blocked:
                record(
                    tr.blocked_tool_event(
                        step, call.name, call.arguments or call.raw_arguments
                    )
                )
            names = ", ".join(c.name for c in blocked)
            return stop(
                "refused", message=f"tool {names} is not on the allowlist; not executed"
            )

        finals = [c for c in turn.tool_calls if c.name == FINAL]
        if finals:
            final, problem = validate_final(finals[0].arguments)
            if final is None:
                for call in turn.tool_calls:
                    reply = (
                        f"invalid final_answer: {problem}"
                        if call.name == FINAL
                        else "not executed: this turn also had a final_answer"
                    )
                    messages.append(self.llm.tool_message(call, {"error": reply}))
                return self._nudge(
                    step, f"invalid final_answer: {problem}", None, state, record, stop
                )
            unknown = set(final["cited_chunks"]) - state.retrieved
            return stop(final["status"], final, unknown)

        for index, call in enumerate(turn.tool_calls):
            if index >= self.config["max_tools_per_turn"]:
                reply = {
                    "error": {
                        "kind": "permanent",
                        "message": f"not executed: at most "
                        f"{self.config['max_tools_per_turn']} tool calls per turn",
                    }
                }
                messages.append(self.llm.tool_message(call, reply))
                continue
            outcome = self._execute(step, call, messages, state, record, stop)
            if outcome is not None:
                return outcome
        return None

    def _nudge(self, step, reason, messages, state: RunState, record, stop):
        if state.nudged:
            return stop("error", message=f"{reason}, after one reminder")
        state.nudged = True
        record(tr.nudge_event(step, reason))
        if messages is not None:
            messages.append({"role": "user", "content": NUDGE})
        return None

    def _execute(self, step, call: ToolCall, messages, state: RunState, record, stop):
        if call.arguments is None:
            output = {
                "error": {
                    "kind": "permanent",
                    "message": f"arguments are not a JSON object: {call.raw_arguments[:200]}",
                }
            }
            record(tr.tool_event(step, call.name, call.raw_arguments, output, 0.0))
            messages.append(self.llm.tool_message(call, output))
            return None

        # Only successes and permanent errors are remembered: a retry after a
        # transient error is a legitimate new attempt.
        key = call_key(call.name, call.arguments)
        if key in state.done:
            state.repeats += 1
            record(
                tr.duplicate_call_event(step, call.name, call.arguments, state.repeats)
            )
            if state.repeats >= 2:
                return stop(
                    "repeated_call",
                    message=f"{call.name} repeated with identical arguments again",
                )
            messages.append(
                self.llm.tool_message(
                    call,
                    {
                        "error": {
                            "kind": "permanent",
                            "message": "duplicate call: you already called "
                            f"{call.name} with these arguments; use the earlier result",
                        }
                    },
                )
            )
            return None

        started = time.perf_counter()
        output = self.tools.call(call.name, call.arguments)
        latency = time.perf_counter() - started
        record(tr.tool_event(step, call.name, call.arguments, output, latency))
        if "error" in output:
            state.last_error = {"tool": call.name, **output["error"]}
            if output["error"]["kind"] == "permanent":
                state.done[key] = "permanent"
        else:
            state.done[key] = "ok"
            if call.name == "retrieve":
                state.retrieved |= {c["chunk_id"] for c in output["result"]["chunks"]}
        messages.append(self.llm.tool_message(call, output))
        return None


def run_task(
    agent: Agent,
    task: str,
    trace_dir: str | Path,
    start: dict,
    emit: Callable[[dict], None] | None = None,
) -> tuple[dict, Path]:
    path = Path(trace_dir) / f"{start['run_id']}.jsonl"
    with tr.TraceWriter(path) as writer:

        def record(event: dict) -> None:
            writer.write(event)
            if emit:
                emit(event)

        record(start)
        result = agent.run(task, record)
    return result, path


def start_for(
    agent: Agent, task: str, temperature: float, commit: str, faults: dict
) -> dict:
    return tr.start_event(
        tr.new_run_id(),
        task,
        agent.config,
        temperature,
        agent.prices,
        commit,
        prompt_sha("agent_system"),
        agent_config_sha(agent.config),
        faults,
    )
