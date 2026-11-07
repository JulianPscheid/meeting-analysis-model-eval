#!/usr/bin/env python3
# Copyright 2026 Julian Pscheid
"""Generation and run provenance; scoring changes belong in evaluate.py."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import pathlib
import platform
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


ACK = "I am ready to assist you. Please provide the transcript and any relevant context."
# Generation uses only the input modes and output kinds, not scoring checks or rubrics.
INTENTS = {
    "summary": {"kind": "json", "legacy": True},
    "notes": {"kind": "markdown", "legacy": True},
    "speaker_identification": {"kind": "json"},
    "chat": {"kind": "markdown"},
    "feedback_analysis": {"kind": "json"},
    "feedback_evaluation": {"kind": "json"},
    "transcript_summary": {"kind": "plain"},
    "highlight_analysis": {"kind": "xml"},
    "topic_overview": {"kind": "json"},
    "transcript_cleanup": {"kind": "json"},
}


def build_messages(
    prompt: str,
    transcript: str,
    duration: str,
    app_user: str,
    language: str,
    context: str | None,
) -> list[dict[str, str]]:
    dynamic = context or (
        f"The app user is {app_user}. The session lasted {duration}. "
        f"Respond in {language}."
    )
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": ACK},
        {
            "role": "user",
            "content": f"{dynamic}\n\n<transcript>{transcript}</transcript> /no_think",
        },
    ]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_utf8(path: str | pathlib.Path) -> str:
    return pathlib.Path(path).read_bytes().decode("utf-8")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_json(url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail[:500]}") from error


def _stream_completion(url: str, body: dict, timeout: float, runaway_repeats: int = 6,
                       runaway_ngram: int = 12, runaway_tail: int = 512) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    result = {"choices": [{"finish_reason": None, "message": {"content": "", "reasoning_content": ""}}]}
    choice = result["choices"][0]
    parts = {"content": [], "reasoning_content": []}
    tails = {"content": "", "reasoning_content": ""}
    deadline = time.monotonic() + timeout
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if time.monotonic() > deadline:
                result["error"] = "stream request timeout"
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            for field in ("usage", "timings", "error"):
                if field in event:
                    result[field] = event[field]
            settings = event.get("generation_settings", event.get("__verbose", {}).get("generation_settings"))
            if settings is not None:
                result["generation_settings"] = settings
            delta_choice = _first_choice(event)
            if delta_choice.get("finish_reason") is not None:
                choice["finish_reason"] = delta_choice["finish_reason"]
            runaway = False
            for field in parts:
                text = (delta_choice.get("delta") or {}).get(field) or ""
                parts[field].append(text)
                if text and runaway_repeats:
                    # Bound detection work; the separate fragments retain the exact output.
                    tails[field] = tails[field] + text
                    words = tails[field].split()
                    if len(words) > runaway_tail:
                        tails[field] = " ".join(words[-runaway_tail:]) + (" " if tails[field][-1:].isspace() else "")
                    runaway |= _repetition(tails[field], runaway_ngram)[1] >= runaway_repeats
            if runaway:
                choice["finish_reason"] = "runaway_stopped"
                # Fixed worker slots make this snapshot belong to this still-open trial.
                try:
                    with urllib.request.urlopen(url.split("/v1/")[0] + "/slots", timeout=min(timeout, 5)) as slots:
                        result["generation_settings"] = next(slot["params"] for slot in json.load(slots)
                            if slot["id"] == body["id_slot"])
                    result["generation_settings_source"] = "slots"
                except (OSError, ValueError, KeyError, StopIteration) as error:
                    result["error"] = f"runaway sampler snapshot failed: {error}"
                break  # Closing the response cancels generation on the server.
            if result.get("error") is not None:
                break
    choice["message"] = {field: "".join(fragments) for field, fragments in parts.items()}
    return result


def _wait_for_completion(url: str, kwargs: dict, process: subprocess.Popen, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    body = {
        "messages": [{"role": "user", "content": "Reply OK."}],
        "max_tokens": 1,
        "temperature": 0,
        "cache_prompt": False,
        "stream": False,
    }
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    last_error = "server did not answer"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited {process.returncode} while loading")
        try:
            response = _post_json(url, body, 15)
            if response.get("choices"):
                return
            last_error = f"completion had no choices: {response}"
        except Exception as error:  # readiness failures are retried until the deadline
            last_error = str(error)
        time.sleep(2)
    raise RuntimeError(f"llama-server readiness timeout: {last_error}")


def _assert_metal(log_path: pathlib.Path, server: str | None = None) -> None:
    """Refuse to measure unless a real Metal device is present and no fallback fired.

    llama-server does NOT print device/backend lines into its captured stdout+stderr at
    default verbosity, so grepping its log for "GPU name:" fails on every healthy run.
    The authoritative source is the binary's own `--list-devices`, which prints e.g.
    "MTL0: Apple ... (... MiB)" and "(none)" when no accelerator exists.
    The server log is still scanned, but only for explicit fallback markers.
    """
    log = log_path.read_text(encoding="utf-8", errors="replace")
    bad = ("failed to create command queue", "GPU name: (null)", "falling back to CPU")
    hit = next((marker for marker in bad if marker in log), None)
    if hit:
        raise RuntimeError(
            f"Metal fallback marker {hit!r} in {log_path}; refusing CPU/BLAS numbers."
        )
    if server is None:
        return
    listing = subprocess.run(
        [server, "--list-devices"], capture_output=True, text=True, timeout=120
    )
    devices = f"{listing.stdout}\n{listing.stderr}"
    if not re.search(r"^\s*(?:-\s*)?MTL\d+\s*:.*Apple", devices, re.IGNORECASE | re.MULTILINE):
        raise RuntimeError(
            "no Apple Metal device in `--list-devices`; refusing CPU/BLAS fallback.\n"
            f"{devices.strip()[:500]}"
        )


def _file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _command_text(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{completed.stdout}{completed.stderr}".strip()[:500] or None


def _version_lines(text: str | None) -> str | None:
    # Keep only the build identity; device-init lines carry free-memory figures that vary.
    lines = [
        line.strip()
        for line in (text or "").splitlines()
        if re.match(r"^\s*(version:|built with)", line)
    ]
    return "\n".join(lines) or None


def _host() -> dict:
    host = {"platform": platform.platform(), "machine": platform.machine()}
    if sys.platform == "darwin":
        for key, command in (
            ("model", ["sysctl", "-n", "hw.model"]),
            ("cpu", ["sysctl", "-n", "machdep.cpu.brand_string"]),
            ("memory_bytes", ["sysctl", "-n", "hw.memsize"]),
            ("os_build", ["sw_vers", "-buildVersion"]),
        ):
            host[key] = _command_text(command)
    return host


def reuse_key(
    args: argparse.Namespace,
    prompt: str,
    grammar: str | None,
    messages: list[dict[str, str]],
    transcript: str,
    kwargs: dict,
) -> dict:
    """Everything that must match before stored run records may stand in for a new run."""
    # Resolve symlinks: the loader finds shared libraries beside the real binary.
    server = pathlib.Path(args.server).resolve()
    libraries = sorted(server.parent.glob("lib*.dylib")) + sorted(server.parent.glob("lib*.so*"))
    return {
        "host": _host(),
        "server_version": _version_lines(_command_text([str(server), "--version"])),
        "server_sha256": _file_sha256(server),
        "server_libraries_sha256": {path.name: _file_sha256(path) for path in libraries},
        "generation_code_sha256": _file_sha256(__file__),
        "model_sha256": _file_sha256(args.model),
        "intent": args.intent,
        "prompt_sha256": _sha256_text(prompt),
        "grammar_sha256": _sha256_text(grammar) if grammar is not None else None,
        # The rendered messages cover --context, or --duration/--app-user/--language without it.
        "messages_sha256": _sha256_text(json.dumps(messages, ensure_ascii=False)),
        "transcript_sha256": _sha256_text(transcript),
        "chat_template_kwargs": json.dumps(kwargs, sort_keys=True),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "sampler_settings": _sampler_settings(args, args.seed),
        "n_ctx": args.n_ctx,
        "max_tokens": args.max_tokens,
        "batch": args.batch,
        "gpu_layers": args.gpu_layers,
        "require_metal": args.require_metal,
        "swa_full": args.swa_full,
        "seed": args.seed,
        "trials": args.trials,
    }


def _sampler_settings(args: argparse.Namespace, seed: int) -> dict:
    # Neutral values verified against llama-server's request schema and generation_settings.
    return {"temperature": args.temperature, "top_p": args.top_p, "top_k": max(0, args.top_k),
            "presence_penalty": args.presence_penalty, "seed": seed, "min_p": args.min_p,
            "repeat_last_n": args.n_ctx, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
            "dry_multiplier": 0.0, "xtc_probability": 0.0, "typical_p": 1.0,
            "dynatemp_range": 0.0, "mirostat": 0, "top_n_sigma": -1.0,
            "adaptive_target": -1.0}


def _verify_sampler(reported: dict, requested: dict) -> None:
    for field, expected in requested.items():
        if field not in reported:
            raise ValueError(f"generation_settings missing sampler field {field}")
        actual = reported[field]
        # Integers (seed, top_k, repeat_last_n, mirostat) must match exactly; floats may round-trip.
        matches = (actual == expected if isinstance(expected, int)
                   else math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7))
        if not isinstance(actual, (int, float)) or not matches:
            raise ValueError(f"generation_settings {field}={actual!r}, requested {expected!r}")


def _first_choice(response: dict) -> dict:
    choices = response.get("choices") or []
    return choices[0] if choices else {}


def load_requests(path: str) -> tuple[str, list[dict]]:
    """Read bytes without newline conversion; the file, including formatting, owns its hash."""
    raw = _read_utf8(path)
    data = json.loads(raw)
    cases = data if isinstance(data, list) else [data]
    if not cases:
        raise ValueError("request file must contain at least one case")
    labels = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {"label", "maxTokens", "grammar", "messages", "stream"}:
            raise ValueError("request case must be an object with label, maxTokens, grammar, messages")
        label = case.get("label")
        if not isinstance(label, str) or not label.strip() or label in labels:
            raise ValueError("request case labels must be non-empty and unique")
        labels.add(label)
        if type(case.get("maxTokens")) is not int or case["maxTokens"] <= 0:
            raise ValueError("request maxTokens must be a positive integer")
        if "grammar" not in case or not (case["grammar"] is None or isinstance(case["grammar"], str)):
            raise ValueError("request grammar must be GBNF text or null")
        if isinstance(case["grammar"], str) and not case["grammar"].strip():
            raise ValueError("request grammar must be non-empty GBNF text or null")
        if "stream" in case and type(case["stream"]) is not bool:
            raise ValueError("request stream must be a boolean")
        messages = case.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("request messages must be a non-empty list")
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or not isinstance(message["role"], str)
                    or message["role"] not in {"system", "user", "assistant"}
                    or not isinstance(message["content"], str)):
                raise ValueError("request messages require a system/user/assistant role and string content")
    return raw, cases


def _run_cases(args: argparse.Namespace) -> tuple[str, str, str | None, list[dict]]:
    if args.request_file:
        if any(getattr(args, name) is not None for name in
               ("prompt_file", "transcript", "context", "duration", "app_user", "language")):
            raise ValueError("--request-file cannot be combined with legacy prompt/transcript/context flags")
        prompt, requests = load_requests(args.request_file)
        override = _read_utf8(args.grammar_file) if args.grammar_file and args.grammar != "off" else None
        cases = []
        for request in requests:
            grammar = override if args.grammar_file else request["grammar"]
            if args.grammar == "off":
                grammar = None
            if args.grammar == "on" and not grammar:
                raise ValueError("--grammar on requires GBNF in the request or --grammar-file")
            cases.append({"label": request["label"], "messages": request["messages"],
                          "grammar": grammar, "maxTokens": args.max_tokens if args.max_tokens is not None
                          else request["maxTokens"]})
        return prompt, "", None, cases
    required = ("prompt_file", "transcript", "duration", "app_user", "language", "max_tokens")
    missing = ["--" + name.replace("_", "-") for name in required if getattr(args, name) is None]
    if missing:
        raise ValueError(", ".join(missing) + " required without --request-file")
    if not INTENTS[args.intent].get("legacy"):
        raise ValueError(f"--intent {args.intent} requires --request-file")
    prompt = _read_utf8(args.prompt_file)
    grammar_mode = args.grammar or ("on" if args.grammar_file else "off")
    if INTENTS[args.intent]["kind"] != "json" and (args.grammar_file or grammar_mode != "off"):
        raise ValueError(f"--intent {args.intent} does not support JSON grammar")
    if grammar_mode == "on" and not args.grammar_file:
        raise ValueError("--grammar on requires --grammar-file")
    grammar = _read_utf8(args.grammar_file) if grammar_mode == "on" else None
    transcript = pathlib.Path(args.transcript).read_text(encoding="utf-8")
    context = pathlib.Path(args.context).read_text(encoding="utf-8") if args.context else None
    messages = build_messages(prompt, transcript, args.duration, args.app_user, args.language, context)
    return prompt, transcript, context, [
        {"label": None, "messages": messages, "grammar": grammar, "maxTokens": args.max_tokens}
    ]


def command_run(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise ValueError("--trials must be positive")
    if args.parallel < 1:
        raise ValueError("--parallel must be positive")
    if (args.runaway_repeats < 0 or args.runaway_repeats == 1 or args.runaway_ngram < 1
            or args.runaway_tail < args.runaway_ngram * max(2, args.runaway_repeats)):
        raise ValueError("runaway repeats must be 0 or >=2; tail must fit repeated ngrams")
    if min(args.n_ctx, args.batch, args.gpu_layers) <= 0 or (
        args.max_tokens is not None and args.max_tokens <= 0
    ):
        raise ValueError("context, token, batch, and GPU-layer values must be positive")
    # top_k <= 0 disables the filter in llama.cpp.
    if (args.temperature < 0 or not 0 < args.top_p <= 1 or args.top_k < -1
            or not 0 <= args.min_p <= 1):
        raise ValueError("invalid sampling parameters")
    label = args.label
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise ValueError("label may contain only letters, digits, dot, underscore, and hyphen")
    prompt, transcript, context, cases = _run_cases(args)
    messages, grammar = cases[0]["messages"], cases[0]["grammar"]
    kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(kwargs, dict):
        raise ValueError("--chat-template-kwargs must decode to an object")

    key = reuse_key(args, prompt, grammar, messages, transcript, kwargs)
    key["runaway_stop"] = {"repeats": args.runaway_repeats, "ngram": args.runaway_ngram, "tail": args.runaway_tail}
    if args.parallel != 1:
        key["parallel"] = args.parallel
    if args.request_file:
        # Preserve the old key's fields and meaning on the legacy path. Request arms cover
        # every effective case as well as the exact source bytes (prompt_sha256).
        key["messages_sha256"] = _sha256_text(json.dumps([c["messages"] for c in cases], ensure_ascii=False))
        key["grammar_sha256"] = _sha256_text(json.dumps([c["grammar"] for c in cases], ensure_ascii=False))
        key["max_tokens"] = [c["maxTokens"] for c in cases]
        key["request_cases_sha256"] = _sha256_text(json.dumps(cases, ensure_ascii=False, sort_keys=True))
    manifest = {
        "schema_version": 2,
        "label": label,
        "reuse_key": key,
        "reuse_key_sha256": _sha256_text(json.dumps(key, sort_keys=True)),
    }
    rendered_manifest = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.key_only:
        sys.stdout.write(rendered_manifest)
        return 0

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / f"{label}.runs.jsonl"
    if results_path.exists():
        raise FileExistsError(f"refusing to append to existing {results_path}")
    # A manifest from an earlier run must not vouch for the records this run writes.
    (out / f"{label}.manifest.json").unlink(missing_ok=True)
    log_path = out / f"{label}.server.log"
    port = _free_port()
    command = [
        str(pathlib.Path(args.server)),
        "-m",
        str(pathlib.Path(args.model)),
        "-c",
        str(args.n_ctx * args.parallel),
        "-ngl",
        str(args.gpu_layers),
        "-b",
        str(args.batch),
        "-fa",
        "on",
        "--jinja",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "-np",
        str(args.parallel),
        "--slots",
    ]
    if args.swa_full == "on":
        command.append("--swa-full")

    failed = False
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            _wait_for_completion(url, kwargs, process, args.load_timeout)
            log_file.flush()
            if args.require_metal:
                _assert_metal(log_path, args.server)

            slot_ids = queue.SimpleQueue()
            for slot_id in range(args.parallel):
                slot_ids.put(slot_id)
            worker = threading.local()

            def assign_slot() -> None:
                worker.slot_id = slot_ids.get()

            def run_trial(item: tuple) -> dict:
                case, trial = item
                seed = args.seed + trial - 1
                grammar = case["grammar"]
                sampler = _sampler_settings(args, seed)
                body = {"messages": case["messages"], "max_tokens": case["maxTokens"],
                        **sampler, "cache_prompt": False, "stream": True, "verbose": True,
                        "stream_options": {"include_usage": True}, "id_slot": worker.slot_id}
                if grammar is not None:
                    body["grammar"] = grammar
                if kwargs:
                    body["chat_template_kwargs"] = kwargs
                record = {
                    "label": label, "intent": args.intent, "trial": trial, "seed": seed,
                    "model_file": pathlib.Path(args.model).name, "prompt_sha256": _sha256_text(prompt),
                    "grammar": "on" if grammar is not None else "off",
                    "grammar_sha256": _sha256_text(grammar) if grammar is not None else None,
                    "transcript_sha256": _sha256_text(transcript), "parallel": args.parallel,
                    "finish": None, "content": "", "reasoning_chars": 0,
                    "usage": None, "timings": None, "error": None,
                    "sampler_settings": sampler, "generation_settings": None,
                }
                if args.request_file:
                    record.update(input_mode="request_file", case_label=case["label"],
                                  request_messages=case["messages"], max_tokens=case["maxTokens"])
                if context is not None:
                    record["app_supplied_context"] = context
                started = time.monotonic()
                try:
                    response = _stream_completion(url, body, args.request_timeout, args.runaway_repeats,
                                                  args.runaway_ngram, args.runaway_tail)
                    choice = _first_choice(response)
                    message = choice.get("message") or {}
                    record.update(finish=choice.get("finish_reason"), content=message.get("content") or "",
                                  reasoning_chars=len(message.get("reasoning_content") or ""),
                                  usage=response.get("usage"), timings=response.get("timings"),
                                  error=response.get("error"), generation_settings=response.get("generation_settings"),
                                  generation_settings_source=response.get("generation_settings_source", "completion"))
                    _verify_sampler(record["generation_settings"] or {}, sampler)
                except Exception as error:
                    record["error"] = str(error)
                record["elapsed_s"] = round(time.monotonic() - started, 3)
                return record

            reported_settings = []
            trials = ((case, trial) for case in cases for trial in range(1, args.trials + 1))
            with results_path.open("w", encoding="utf-8") as results_file, concurrent.futures.ThreadPoolExecutor(
                    max_workers=args.parallel, initializer=assign_slot) as executor:
                try:
                    for record in executor.map(run_trial, trials):
                        failed |= record["error"] is not None or record["finish"] is None
                        reported_settings.append(record["generation_settings"])
                        results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        results_file.flush()
                except BaseException:
                    process.terminate()  # Unblock active HTTP reads before the pool joins.
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    # Only a complete, error-free run gets a reuse key; a killed or failed run leaves none.
    if not failed:
        manifest.update(generation_settings=reported_settings, parallel=args.parallel,
                        per_trial_speed_comparable=args.parallel == 1)
        (out / f"{label}.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


def _repetition(text: str, size: int = 12) -> tuple[int, int]:
    words = text.split()
    grams = collections.Counter(
        tuple(words[index : index + size])
        for index in range(max(0, len(words) - size + 1))
    )
    repeated = sum(count - 1 for count in grams.values() if count > 1)
    return repeated, max(grams.values(), default=0)


def add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    run = subparsers.add_parser("run", help="run one GGUF through llama-server")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-file")
    source.add_argument("--request-file", help="exact request object or list of cases; messages are sent verbatim")
    run.add_argument("--grammar-file")
    run.add_argument("--intent", choices=INTENTS, required=True)
    run.add_argument("--server", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--transcript")
    run.add_argument("--context")
    run.add_argument("--out", required=True)
    run.add_argument("--duration")
    run.add_argument("--app-user")
    run.add_argument("--language")
    run.add_argument("--trials", type=int, default=3)
    run.add_argument("--parallel", type=int, default=1, help="concurrent llama-server slots; timings are contended above 1")
    run.add_argument("--runaway-repeats", type=int, default=6, help="stop on repeated tail ngram; 0 disables")
    run.add_argument("--runaway-ngram", type=int, default=12)
    run.add_argument("--runaway-tail", type=int, default=512, help="tail size in whitespace words")
    run.add_argument("--seed", type=int, default=20260901)
    run.add_argument("--n-ctx", type=int, required=True)
    run.add_argument("--max-tokens", type=int, help="override request maxTokens (required in prompt mode)")
    run.add_argument("--batch", type=int, required=True)
    run.add_argument("--gpu-layers", type=int, default=999)
    run.add_argument("--swa-full", choices=("on", "off"), required=True)
    run.add_argument("--temperature", type=float, required=True)
    run.add_argument("--top-p", type=float, required=True)
    run.add_argument("--top-k", type=int, required=True)
    # llama-server otherwise applies its own min_p default (0.05), which few publishers use.
    run.add_argument("--min-p", type=float, default=0.0)
    run.add_argument("--presence-penalty", type=float, required=True)
    run.add_argument("--grammar", choices=("on", "off"))
    run.add_argument("--chat-template-kwargs", default="{}")
    run.add_argument("--load-timeout", type=int, default=600)
    run.add_argument("--request-timeout", type=int, default=1800)
    run.add_argument("--require-metal", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument(
        "--key-only",
        action="store_true",
        help="print the manifest reuse key and exit without starting llama-server",
    )
    run.set_defaults(func=command_run)

