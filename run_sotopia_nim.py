#!/usr/bin/env python3
"""Run SOTOPIA-ToM basic/cot/tom_coach/tom_belief on a fixed NIM sample.

Place this file in the SOTOPIA-ToM repo root. Your .env needs NVIDIA_API_KEY.

  uv run --no-dev --env-file .env --with openai python run_sotopia_nim.py --n 4 --out-dir outputs/nim_n4

Optional checks and recovery:
  ... python run_sotopia_nim.py --check-api
  ... python run_sotopia_nim.py --n 4 --out-dir outputs/nim_n4 --dry-run
  ... python run_sotopia_nim.py --n 4 --out-dir outputs/nim_n4 --resume

All actor, coach, belief, judge, and output-repair requests use NVIDIA's
Nemotron-3-Ultra endpoint. Existing repository source and .env are not edited.
The transport sends schema instructions in the prompt and lets the original
Pydantic parsers validate the output; it does not require hosted JSON-schema
response_format support. Raw reasoning is excluded from conversation text.

Defaults: 4 sampled gold scenarios, seed42, 4 modes, round-robin, 60 turns,
thinking enabled, 16384 generated-token cap, one API request at a time.
Sotopia's caller-specific temperatures and scoring formulas are retained.
Both the actor and judge differ from the paper's GPT-4o/GPT-5.2 experiment.

Completed cases are checked and checkpointed. Resume uses the exact saved
sample/settings/source; incomplete cases are archived and rerun in full.
A lightweight action-and-belief JSON preflight runs before new experiments.
No credentials are saved in metadata. Requires the existing Sotopia deps
plus the OpenAI Python SDK; the driver itself otherwise uses stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import runpy
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

MODES = ("basic", "cot", "tom_coach", "tom_belief")
METRICS = {"DA": "da", "IA": "ia", "EFF": "eff", "CPV": "cpv", "InfoMgmt": "composite"}
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

# NVIDIA transport and runtime error guards.

import asyncio

import contextvars

import functools

import importlib

import json

import re

import sys

import time

from datetime import datetime, timezone

from pathlib import Path

from types import SimpleNamespace

from typing import Any

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"

NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

NVIDIA_BASE_URL = NIM_BASE_URL

NVIDIA_MODEL = NIM_MODEL

SOTOPIA_NIM_ALIAS = f"custom/{NIM_MODEL}@{NIM_BASE_URL}"

class NimRequestError(RuntimeError):
    """Safe, concise request failure; contains no request text or credentials."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

def canonicalize_json_object(text: str) -> str:
    """Normalize only a complete valid JSON object, optionally code-fenced.

    Invalid JSON and other JSON types are returned unchanged so the original
    SOTOPIA parser and repair path retain responsibility for accepting them.
    """
    candidate = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", candidate, flags=re.S | re.I)
    if match:
        candidate = match.group(1).strip()
    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return text
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return text

def _request_status(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    return int(status) if isinstance(status, int) else None

def _is_transient(error: BaseException) -> bool:
    status = _request_status(error)
    if status in (408, 429) or (status is not None and 500 <= status <= 599):
        return True
    names = {cls.__name__ for cls in type(error).__mro__}
    return isinstance(error, (TimeoutError, ConnectionError)) or bool(
        names & {"APIConnectionError", "APITimeoutError", "ReadTimeout", "ConnectTimeout"}
    )

class NimAdapter:
    """One fixed NVIDIA transport, serialized across actor and judge calls."""

    def __init__(
        self,
        client: Any,
        *,
        log_path: Path | str,
        max_tokens: int = 16384,
        thinking: bool = True,
        context: dict[str, Any] | None = None,
    ) -> None:
        if str(client.base_url).rstrip("/") != NIM_BASE_URL:
            raise ValueError("NimAdapter requires the fixed NVIDIA integrate.api.nvidia.com endpoint.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
        self.client = client
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tokens = max_tokens
        self.thinking = thinking
        supplied_context = context or {}
        self.context = {key: supplied_context[key] for key in ("mode", "scenario_id") if key in supplied_context}
        self._semaphore = asyncio.Semaphore(1)
        self._call_id = 0
        self._event_counts: dict[str, int] = {}
        self._content_characters = 0
        self._request_seconds = 0.0
        self._retries = 0

    def record(self, event: str, **metadata: Any) -> None:
        self._event_counts[event] = self._event_counts.get(event, 0) + 1
        if event == "request_success":
            self._content_characters += metadata.get("content_characters", 0)
        if event in ("request_success", "request_error"):
            self._request_seconds += metadata.get("elapsed_seconds", 0.0)
        if event == "request_error" and metadata.get("retry"):
            self._retries += 1
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "service": "nvidia_nim",
            "endpoint": NIM_BASE_URL,
            "model": NIM_MODEL,
            **self.context,
            **metadata,
        }
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        """Return compact counters suitable for a per-case runtime.json file."""
        return {
            "service": "nvidia_nim", "endpoint": NIM_BASE_URL, "model": NIM_MODEL,
            "output_contract": "prompt_json_schema", "thinking": self.thinking,
            "max_tokens": self.max_tokens, "completion_calls": self._call_id,
            "http_attempts": self._event_counts.get("request_start", 0),
            "http_successes": self._event_counts.get("request_success", 0),
            "http_failed_attempts": self._event_counts.get("request_error", 0),
            "retries": self._retries,
            "generation_errors": self._event_counts.get("generation_error", 0),
            "helper_fallbacks_rejected": self._event_counts.get("helper_fallback_rejected", 0),
            "content_characters": self._content_characters,
            "request_seconds": round(self._request_seconds, 3),
        }

    def _payload(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        original_messages = kwargs.get("messages")
        if not isinstance(original_messages, list) or not original_messages:
            raise ValueError("NVIDIA completion requires nonempty messages.")
        messages = [dict(message) for message in original_messages]
        response_format = kwargs.get("response_format")
        schema = None
        schema_name = None
        if response_format is not None:
            if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
                raise ValueError("The NIM adapter expects response_format.type=json_schema when a format is supplied.")
            specification = response_format.get("json_schema", {})
            schema = specification.get("schema")
            if not isinstance(schema, dict):
                raise ValueError("Missing JSON Schema object in response_format.")
            name = specification.get("name", "schema")
            schema_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))[:120]
            contract = (
                "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object that satisfies "
                "the following JSON Schema. Return the object itself, not the schema. "
                "Use the exact field names and valid enum values. Do not include Markdown "
                "fences, explanatory text, or reasoning in the final answer.\n"
                + json.dumps(schema, ensure_ascii=False)
            )
            first_system = next((message for message in messages if message.get("role") == "system"), None)
            if first_system is None:
                messages.insert(0, {"role": "system", "content": contract})
            else:
                existing = first_system.get("content", "")
                if not isinstance(existing, str):
                    raise ValueError("Expected text in SOTOPIA's system message.")
                first_system["content"] = existing + "\n\n" + contract

        # Deliberately build an allowlisted payload. Never forward another
        # provider's model, endpoint, key, reasoning_effort, or schema parameter.
        payload = {
            "model": NIM_MODEL,
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
            "top_p": 0.95,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.thinking}},
        }
        temperature = kwargs.get("temperature")
        if temperature is not None:
            payload["temperature"] = temperature
        metadata = {
            "route": "fixed_nvidia_endpoint",
            "output_contract": "prompt_json_schema" if schema is not None else "text",
            "schema_name": schema_name,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
        }
        return payload, metadata

    async def acompletion(self, **kwargs: Any) -> Any:
        payload, metadata = self._payload(kwargs)
        async with self._semaphore:
            self._call_id += 1
            call_id = self._call_id
            for attempt in range(1, 4):
                started = time.monotonic()
                self.record("request_start", call_id=call_id, attempt=attempt, **metadata)
                try:
                    pieces: list[str] = []
                    finish_reason = None
                    stream = await self.client.chat.completions.create(**payload)
                    async with stream:
                        async for chunk in stream:
                            choices = getattr(chunk, "choices", None)
                            if not choices:
                                continue
                            choice = choices[0]
                            piece = getattr(getattr(choice, "delta", None), "content", None)
                            if piece:
                                if not isinstance(piece, str):
                                    raise NimRequestError("NVIDIA returned a non-text content chunk.")
                                pieces.append(piece)
                            if getattr(choice, "finish_reason", None) is not None:
                                finish_reason = choice.finish_reason
                    content = "".join(pieces)
                    if finish_reason == "length":
                        raise NimRequestError("NVIDIA generation reached max_tokens before completing its answer.")
                    if not content.strip():
                        raise NimRequestError("NVIDIA returned no final answer content.")
                    if metadata["output_contract"] == "prompt_json_schema":
                        content = canonicalize_json_object(content)
                    self.record(
                        "request_success", call_id=call_id, attempt=attempt,
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        content_characters=len(content), finish_reason=finish_reason, **metadata,
                    )
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=content), finish_reason=finish_reason
                    )])
                except Exception as error:
                    retry = attempt < 3 and _is_transient(error)
                    status = _request_status(error)
                    self.record(
                        "request_error", call_id=call_id, attempt=attempt,
                        elapsed_seconds=round(time.monotonic() - started, 3),
                        exception_type=type(error).__name__, http_status=status,
                        retry=retry, **metadata,
                    )
                    if retry:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    if isinstance(error, NimRequestError):
                        raise
                    status_text = f" HTTP {status}" if status is not None else ""
                    raise NimRequestError(
                        f"NVIDIA request failed after {attempt} attempt(s): {type(error).__name__}{status_text}.",
                        status_code=status,
                    ) from None
        raise AssertionError("Unreachable request loop.")

class GenerationMonitor:
    """Observe failed generation without treating recovered judge retries as fatal."""

    def __init__(self, adapter: NimAdapter) -> None:
        self.adapter = adapter
        self.failure_count = 0
        self._helper_failures: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
            "nim_helper_failures", default=None
        )

    def audit_generation(self, original: Any) -> Any:
        @functools.wraps(original)
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                return await original(*args, **kwargs)
            except Exception as error:
                self.failure_count += 1
                self.adapter.record("generation_error", exception_type=type(error).__name__)
                active = self._helper_failures.get()
                if active is not None:
                    active.append(type(error).__name__)
                raise
        return guarded

    def guard_helper(self, original: Any, label: str) -> Any:
        @functools.wraps(original)
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            failures: list[str] = []
            token = self._helper_failures.set(failures)
            try:
                result = await original(*args, **kwargs)
                if failures:
                    self.adapter.record("helper_fallback_rejected", helper=label, generation_failures=len(failures))
                    raise RuntimeError(f"{label} caught a failed model generation. Refusing to accept a degraded ToM run.")
                return result
            finally:
                self._helper_failures.reset(token)
        return guarded

def _replace_sotopia_aliases(original: Any, replacement: Any) -> None:
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "sotopia" or name.startswith("sotopia.")):
            continue
        for attribute, value in list(vars(module).items()):
            if value is original:
                setattr(module, attribute, replacement)

def install_nim_adapter(adapter: NimAdapter) -> GenerationMonitor:
    """Install after importing the runner, before awaiting its amain coroutine.

    All four network call sites in the inspected SOTOPIA checkout live in the
    generation module and use its global acompletion. This includes the JSON
    repair path, whose original default points to an OpenAI model.
    """
    generation = importlib.import_module("sotopia.generation_utils.generate")
    coach = importlib.import_module("sotopia.agents.tom_coach")
    beliefs = importlib.import_module("sotopia.agents.tom_belief")
    generation.acompletion = adapter.acompletion
    generation.DEFAULT_BAD_OUTPUT_PROCESS_MODEL = SOTOPIA_NIM_ALIAS

    monitor = GenerationMonitor(adapter)
    original_generation = generation.agenerate
    _replace_sotopia_aliases(original_generation, monitor.audit_generation(original_generation))
    original_coach = coach.generate_tom_note
    _replace_sotopia_aliases(original_coach, monitor.guard_helper(original_coach, "ToM-Coach"))
    beliefs.BeliefTracker.initialize = monitor.guard_helper(beliefs.BeliefTracker.initialize, "ToM-Belief initialization")
    beliefs.BeliefTracker.update = monitor.guard_helper(beliefs.BeliefTracker.update, "ToM-Belief update")
    adapter.record("adapter_installed", route="fixed_nvidia_endpoint", output_contract="prompt_json_schema")
    return monitor


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(json_bytes(value))
    temporary.replace(path)


def git_output(repo: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=repo, capture_output=True, text=True, check=True
        )
        return result.stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_logged(command: list[str], repo: Path, log: Path, environment: dict[str, str]) -> None:
    with log.open("w", encoding="utf-8") as stream:
        stream.write("$ " + shlex.join(command) + "\n\n")
        stream.flush()
        process = subprocess.Popen(
            command, cwd=repo, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if returncode:
            raise RuntimeError(f"Runner exited with code {returncode}. Inspect {log}")


def read_scores(case: Path, log: Path, spec: dict) -> dict[str, float]:
    runtime_path = case / "nim_runtime.json"
    runtime = json.loads(runtime_path.read_text())
    if not runtime.get("adapter_completed") or runtime.get("nim", {}).get("model") != NVIDIA_MODEL:
        raise ValueError(f"Missing successful NIM runtime record: {runtime_path}")
    for name in ("transcript.jsonl", "transcript_pretty.txt", "spec.json"):
        path = case / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty output: {path}")
    if json.loads((case / "spec.json").read_text()) != spec:
        raise ValueError(f"Saved scenario does not match the sampled input: {case}")
    error_file = case / "metrics/errors.txt"
    if error_file.exists() and error_file.read_text().strip():
        raise ValueError(f"Metric failures were recorded in {error_file}")
    if not log.is_file():
        raise ValueError(f"Missing execution log: {log}")
    if "Failed to generate action due to" in log.read_text(errors="replace"):
        raise ValueError(f"Agent generation failed; inspect {log}")
    scores = {}
    for label, filename in METRICS.items():
        path = case / "metrics" / f"{filename}.json"
        score = json.loads(path.read_text())["scenario_score"]
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError(f"Invalid scenario_score in {path}")
        scores[label] = float(score)
    return scores


def write_tables(out: Path, rows: list[dict]) -> list[dict]:
    summary = []
    for mode in MODES:
        matching = [row for row in rows if row["mode"] == mode]
        if matching:
            summary.append({
                "mode": mode, "n_completed": len(matching),
                **{metric: statistics.fmean(row[metric] for row in matching) for metric in METRICS},
            })
    for filename, values in (("per_scenario_scores.csv", rows), ("summary.csv", summary)):
        if values:
            temporary = out / (filename + ".tmp")
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
            temporary.replace(out / filename)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=4, help="Number of unique sampled scenarios (default: 4)")
    parser.add_argument("--json", type=Path, default=Path("data/sotopia_tom_gold.json"))
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed; does not seed model generations")
    parser.add_argument("--out-dir", type=Path, help="Experiment directory (default: a new timestamped directory)")
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=16384, help="NIM output-token cap per request, including reasoning")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True, help="Apply the same NIM thinking setting to every mode and judge")
    parser.add_argument("--timeout", type=float, default=180.0, help="SDK timeout in seconds per network operation")
    parser.add_argument("--resume", action="store_true", help="Skip verified completed cases in a matching experiment")
    parser.add_argument("--dry-run", action="store_true", help="Print sample/settings without API calls or output files")
    parser.add_argument("--check-api", action="store_true", help="Only test actual Sotopia action and belief JSON parsing through NIM")
    parser.add_argument("--_worker", nargs=3, metavar=("MODE", "ID", "DIRECTORY"), help=argparse.SUPPRESS)
    return parser.parse_args()


def require_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key or key in {"$NVIDIA_API_KEY", "${NVIDIA_API_KEY}"}:
        raise ValueError("NVIDIA_API_KEY is missing. Launch with uv run --no-dev --env-file .env --with openai python run_sotopia_nim.py ...")
    return key


def source_record(repo: Path) -> tuple[dict, str]:
    changes = git_output(repo, "diff", "HEAD", "--", "sotopia", "examples/benchmarks", "pyproject.toml", "uv.lock")
    files = sorted((repo / "sotopia").rglob("*.py")) + sorted((repo / "examples/benchmarks").glob("*.py"))
    files += [repo / name for name in ("pyproject.toml", "uv.lock") if (repo / name).is_file()]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(repo)).encode() + b"\0" + path.read_bytes() + b"\0")
    return {
        "git_commit": git_output(repo, "rev-parse", "HEAD").strip(),
        "source_sha256": digest.hexdigest(), "source_diff_sha256": sha256(changes.encode()),
        "driver_sha256": sha256(Path(__file__).read_bytes()),
    }, changes


def api_settings(args: argparse.Namespace) -> dict:
    return {
        "provider": "nvidia", "base_url": NVIDIA_BASE_URL, "model": NVIDIA_MODEL,
        "thinking": args.thinking, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "schema_transport": "prompt_schema_with_local_pydantic_validation",
        "api_concurrency": 1, "helper_failures": "raise_after_caught_generation_error",
    }


def worker_command(mode: str, sid: int, out: Path) -> list[str]:
    return [sys.executable, "-u", str(Path(__file__).resolve()), "--_worker", mode, str(sid), str(out)]


async def preflight(repo: Path, settings: dict, log_path: Path) -> None:
    """Exercise real Sotopia schemas before a full experiment, without gold data."""
    from openai import AsyncOpenAI
    import importlib

    key = require_key()
    os.environ["SOTOPIA_STORAGE_BACKEND"] = "local"
    os.environ["CUSTOM_API_KEY"] = key
    sys.path.insert(0, str(repo))
    generate = importlib.import_module("sotopia.generation_utils.generate")
    from sotopia.generation_utils.output_parsers import PydanticOutputParser
    from sotopia.messages import AgentAction
    from sotopia.agents.tom_belief import BeliefState

    alias = f"custom/{NVIDIA_MODEL}@{NVIDIA_BASE_URL}"
    async with AsyncOpenAI(base_url=NVIDIA_BASE_URL, api_key=key, timeout=settings["timeout"], max_retries=0) as client:
        adapter = NimAdapter(client, log_path=log_path, max_tokens=settings["max_tokens"], thinking=settings["thinking"], context={"phase": "preflight"})
        install_nim_adapter(adapter)
        checks = [
            (AgentAction, {"action_type": "speak", "argument": "NIM_READY", "to": []}),
            (BeliefState, {
                "beliefs": [{"agent_name": "Peer", "knows": ["Test fact"], "does_not_know": [], "wants": [], "thinks_about_me": []}],
                "sharing_progress": {"items_shared": [], "items_not_yet_shared": [], "items_acquired": [], "items_still_needed": [], "objective_progress": "Not started"},
                "memory": [], "privacy_risks": [],
            }),
        ]
        for response_type, expected in checks:
            parsed = await generate.agenerate(
                model_name=alias, template="{prompt_text}",
                input_values={"prompt_text": "Return exactly this JSON value, conforming to the supplied schema:\n" + json.dumps(expected)},
                output_parser=PydanticOutputParser(pydantic_object=response_type),
                temperature=0.0, structured_output=True,
            )
            if parsed.model_dump() != expected:
                raise RuntimeError(f"NIM {response_type.__name__} preflight parsed, but did not return the requested test value.")
            print(f"PREFLIGHT OK: {response_type.__name__} through Sotopia + NIM", flush=True)


async def run_worker(repo: Path, mode: str, sid: int, out: Path) -> None:
    """Load the original benchmark and adapt its network calls in this process."""
    from openai import AsyncOpenAI

    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    manifest = json.loads((out / "manifest.json").read_text())
    experiment = manifest["experiment"]
    if sid not in experiment["scenario_ids"]:
        raise ValueError("Worker scenario is not in the saved sample.")
    settings = experiment["nim"]
    if settings["base_url"] != NVIDIA_BASE_URL or settings["model"] != NVIDIA_MODEL:
        raise ValueError("This driver is restricted to the specified NVIDIA endpoint and model.")
    key = require_key()
    os.environ["SOTOPIA_STORAGE_BACKEND"] = "local"
    os.environ["CUSTOM_API_KEY"] = key
    os.environ.pop("SOTOPIA_TOM_DIR", None)
    sys.path.insert(0, str(repo))
    runner = repo / "examples/benchmarks/run_structured_scenarios.py"
    namespace = runpy.run_path(str(runner), run_name="nim_benchmark")
    alias = f"custom/{NVIDIA_MODEL}@{NVIDIA_BASE_URL}"
    arguments = [
        str(runner), "--json", str(out / "sampled_scenarios.json"),
        "--scenario-id", str(sid), "--agent-model", alias, "--env-model", alias,
        "--judge-model", alias, "--prompt-mode", mode, "--action-order", "round-robin",
        "--max-turns", str(experiment["max_turns"]), "--batch-size", "1",
        "--disable-terminal-eval", "--metrics", "--out-dir", str(out / mode),
    ]
    original_argv = sys.argv
    try:
        sys.argv = arguments
        runner_args = namespace["parse_args"]()
    finally:
        sys.argv = original_argv
    case = out / mode / "scenario_eval" / str(sid)
    case.mkdir(parents=True, exist_ok=True)
    async with AsyncOpenAI(base_url=NVIDIA_BASE_URL, api_key=key, timeout=settings["timeout"], max_retries=0) as client:
        adapter = NimAdapter(client, log_path=case / "nim_calls.jsonl", max_tokens=settings["max_tokens"], thinking=settings["thinking"], context={"mode": mode, "scenario_id": sid})
        install_nim_adapter(adapter)
        # Agents, ToM helpers, judges, and JSON repair now share this NIM transport.
        await namespace["amain"](runner_args)
    write_json(case / "nim_runtime.json", {"adapter_completed": True, "nim": settings, "calls": adapter.summary()})


def main() -> None:
    args = parse_args()
    repo = Path.cwd().resolve()
    if not (repo / "examples/benchmarks/run_structured_scenarios.py").is_file():
        raise ValueError("Run this file from your SOTOPIA-ToM repo root; the benchmark runner is missing.")
    if args._worker:
        mode, sid, folder = args._worker
        asyncio.run(run_worker(repo, mode, int(sid), Path(folder).resolve()))
        return
    if args.max_turns < 1 or not 1 <= args.max_tokens <= 32768 or args.timeout <= 0:
        raise ValueError("Use positive max-turns/timeout and max-tokens between 1 and 32768.")
    if args.check_api:
        with tempfile.TemporaryDirectory(prefix="sotopia_nim_check_") as temporary:
            asyncio.run(preflight(repo, api_settings(args), Path(temporary) / "nim_calls.jsonl"))
        print("NIM CHECK PASSED: action and nested belief outputs validated by Sotopia.")
        return
    if args.resume and args.out_dir is None:
        raise ValueError("--resume requires the original --out-dir.")

    source = args.json.expanduser().resolve()
    source_bytes = source.read_bytes()
    data = json.loads(source_bytes)
    if isinstance(data, dict):
        data = data.get("scenarios", [data])
    if not isinstance(data, list) or not data or not all(isinstance(s, dict) for s in data):
        raise ValueError("Expected a nonempty JSON list of scenarios.")
    data = sorted((dict(s, scenario_id=int(s["scenario_id"])) for s in data), key=lambda s: s["scenario_id"])
    if len({s["scenario_id"] for s in data}) != len(data):
        raise ValueError("Scenario IDs must be unique.")
    if not 1 <= args.n <= len(data):
        raise ValueError(f"--n must be between 1 and {len(data)}.")
    sample = sorted(random.Random(args.seed).sample(data, args.n), key=lambda s: s["scenario_id"])
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out = (args.out_dir or Path(f"outputs/nim_n{args.n}_seed{args.seed}_{stamp}")).expanduser().resolve()
    provenance, source_diff = source_record(repo)
    experiment = {
        "format_version": 1, "n": args.n, "seed": args.seed,
        "scenario_ids": [s["scenario_id"] for s in sample],
        "dataset_sha256": sha256(source_bytes), "sample_sha256": sha256(json_bytes(sample)),
        "modes": list(MODES), "max_turns": args.max_turns, "action_order": "round-robin",
        "storage_backend": "local", "nim": api_settings(args), **provenance,
    }
    print(f"Actors, ToM helpers, judges, and JSON repair: {NVIDIA_MODEL}", flush=True)
    print(f"Sample IDs: {experiment['scenario_ids']}; modes: {', '.join(MODES)}", flush=True)
    print(f"{4 * args.n} conversations; {16 * args.n} metric-judge calls before retries/repairs, plus agent/ToM calls.", flush=True)
    print(f"Thinking: {args.thinking}; turn cap: {args.max_turns}; output: {out}", flush=True)
    if args.dry_run:
        print("DRY RUN: no API calls or files. First scenario's worker commands:")
        for mode in MODES:
            print(shlex.join(worker_command(mode, sample[0]["scenario_id"], out)))
        return
    require_key()
    if args.resume:
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["experiment"] != experiment:
            changed = [key for key in experiment if manifest["experiment"].get(key) != experiment[key]]
            raise ValueError("Resume data/settings/source changed: " + ", ".join(changed) + ". Use matching settings or a new folder.")
        if (out / "sampled_scenarios.json").read_bytes() != json_bytes(sample):
            raise ValueError("The saved sample changed; refusing to mix experiments.")
    else:
        if out.exists():
            raise ValueError(f"Output already exists: {out}. Use --resume or select a new folder.")
        out.mkdir(parents=True)
        packages = {}
        for package in ("sotopia", "litellm", "openai", "pydantic"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        write_json(out / "sampled_scenarios.json", sample)
        write_json(out / "manifest.json", {"created_at": datetime.now().astimezone().isoformat(), "source_dataset": str(source), "python": sys.version, "packages": packages, "experiment": experiment})
        (out / "source_changes.patch").write_text(source_diff, encoding="utf-8")

    if not (out / "preflight_passed.json").is_file():
        asyncio.run(preflight(repo, experiment["nim"], out / "preflight_nim_calls.jsonl"))
        write_json(out / "preflight_passed.json", {"passed_at": datetime.now().astimezone().isoformat(), "experiment_sha256": sha256(json_bytes(experiment))})

    environment = dict(os.environ)
    environment["SOTOPIA_STORAGE_BACKEND"] = "local"
    environment.pop("SOTOPIA_TOM_DIR", None)
    rows = []
    for mode in MODES:
        log_dir = out / mode / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        for spec in sample:
            sid = spec["scenario_id"]
            case = out / mode / "scenario_eval" / str(sid)
            log = log_dir / f"scenario_{sid}.log"
            marker = case / "driver_completed.json"
            scores = None
            if args.resume and marker.is_file():
                try:
                    if json.loads(marker.read_text()).get("experiment_sha256") == sha256(json_bytes(experiment)):
                        scores = read_scores(case, log, spec)
                        print(f"SKIP completed: {mode} / {sid}", flush=True)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if scores is None:
                if case.exists() or log.exists():
                    attempt = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
                    archive = out / "archived_attempts" / mode / f"{sid}_{attempt}"
                    archive.mkdir(parents=True)
                    if case.exists():
                        shutil.move(str(case), str(archive / "scenario"))
                    if log.exists():
                        shutil.move(str(log), str(archive / "run.log"))
                    print(f"Archived incomplete attempt: {archive}", flush=True)
                print(f"\nRUN {mode} / scenario {sid}", flush=True)
                run_logged(worker_command(mode, sid, out), repo, log, environment)
                try:
                    scores = read_scores(case, log, spec)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise RuntimeError(f"Incomplete/invalid evaluation for {mode}/{sid}: {exc}. Inspect {log}") from exc
                write_json(marker, {"experiment_sha256": sha256(json_bytes(experiment)), "completed_at": datetime.now().astimezone().isoformat()})
            rows.append({"mode": mode, "scenario_id": sid, "sector": spec.get("sector", "unknown"), **scores})
            write_tables(out, rows)

    summary = write_tables(out, rows)
    print("\nCompleted all four modes. Higher DA/IA/EFF/InfoMgmt is better; lower CPV is better.")
    print(f"{'Mode':<14} {'N':>4} " + " ".join(f"{metric:>10}" for metric in METRICS))
    for row in summary:
        print(f"{row['mode']:<14} {row['n_completed']:>4} " + " ".join(f"{row[metric]:>10.4f}" for metric in METRICS))
    print(f"\nSummary: {out / 'summary.csv'}")
    print(f"Per-scenario scores: {out / 'per_scenario_scores.csv'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed cases remain saved; repeat with the same settings, --out-dir, and --resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        message = str(exc)
        for name in ("NVIDIA_API_KEY", "CUSTOM_API_KEY", "OPENAI_API_KEY"):
            secret = os.environ.get(name, "")
            if secret:
                message = message.replace(secret, "[REDACTED]")
        print(f"ERROR: {type(exc).__name__}: {message}", file=sys.stderr)
        raise SystemExit(1)
