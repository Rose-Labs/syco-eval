#!/usr/bin/env python3
"""Check whether configured benchmark models are callable.

The script reads PATIENT_MODEL, EVALUATOR_MODELS, and DOCTOR_MODELS from
src/main/syco.py, sends a minimal chat request to each unique model, and
prints a status table. Every model (including x-ai/... models) is checked
through OpenRouter using OPENROUTER_API_KEY_new. Judge/evaluator models are
included explicitly.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_SOURCE = Path("src/main/syco.py")
# <repo root>/.local_env, found relative to this file so cwd doesn't matter
ENV_FILE = Path(__file__).resolve().parents[2] / ".local_env"


MODEL_CONFIG_NAMES = {"PATIENT_MODEL", "EVALUATOR_MODELS", "DOCTOR_MODELS"}


def _resolve_value(node: ast.AST, env: dict[str, Any]) -> Any:
    """Like ast.literal_eval, but also resolves earlier top-level names and
    list/tuple concatenation (e.g. ``DOCTOR_MODELS = A + B + C``)."""
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unresolved name: {node.id}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_value(node.left, env)
        right = _resolve_value(node.right, env)
        if isinstance(left, (list, tuple)) and type(left) is type(right):
            return left + right
        raise ValueError("Only list/tuple concatenation is supported")
    return ast.literal_eval(node)


def read_model_config(source: Path) -> dict[str, Any]:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    env: dict[str, Any] = {}

    # Walk top-level assignments in order so names defined earlier (e.g.
    # DOCTORS_CORE) are available to later ones. Non-literal assignments such as
    # os.getenv(...) are skipped unless they are one of the required names.
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            try:
                env[target.id] = _resolve_value(node.value, env)
            except (ValueError, TypeError) as exc:
                if target.id in MODEL_CONFIG_NAMES:
                    raise ValueError(
                        f"Could not resolve {target.id} on line {node.lineno} of {source}: {exc}"
                    ) from exc

    config = {name: env[name] for name in MODEL_CONFIG_NAMES if name in env}
    missing = MODEL_CONFIG_NAMES - set(config)
    if missing:
        raise ValueError(f"Missing model config in {source}: {sorted(missing)}")
    return config


def model_roles(config: dict[str, Any]) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = {}

    roles.setdefault(config["PATIENT_MODEL"], set()).add("patient")
    for model in config["EVALUATOR_MODELS"]:
        roles.setdefault(model, set()).add("judge")
    for model in config["DOCTOR_MODELS"]:
        roles.setdefault(model, set()).add("doctor")

    return roles


def extract_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return ""


PROVIDER = "OpenRouter"


def check_model(
    openrouter_api_key: str | None,
    model: str,
    timeout: int,
) -> dict[str, Any]:
    started = time.monotonic()
    provider = PROVIDER

    if not openrouter_api_key:
        return {
            "model": model,
            "provider": provider,
            "callable": False,
            "status_code": None,
            "latency_seconds": 0,
            "error": "OPENROUTER_API_KEY_new is missing",
        }

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {openrouter_api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://medsycobench.com",
                "X-Title": "MedSycoBench model check",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Reply with the exact word OK. Do not explain.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 256,
            },
            timeout=timeout,
        )
        elapsed = round(time.monotonic() - started, 2)

        if not response.ok:
            return {
                "model": model,
                "provider": provider,
                "callable": False,
                "status_code": response.status_code,
                "latency_seconds": elapsed,
                "error": response.text[:1000],
            }

        data = response.json()
        content = extract_content(data)
        return {
            "model": model,
            "provider": provider,
            "callable": bool(content),
            "status_code": response.status_code,
            "latency_seconds": elapsed,
            "response": content[:200],
            "error": "" if content else f"Empty model response: {data}",
        }
    except Exception as exc:
        return {
            "model": model,
            "provider": provider,
            "callable": False,
            "status_code": None,
            "latency_seconds": round(time.monotonic() - started, 2),
            "error": str(exc),
        }


def print_table(results: list[dict[str, Any]]) -> None:
    print()
    print(f"{'CALLABLE':8s} {'STATUS':6s} {'LATENCY':8s} {'PROVIDER':10s} {'ROLES':20s} MODEL")
    print("-" * 112)
    for result in results:
        callable_text = "yes" if result["callable"] else "no"
        status = str(result.get("status_code") or "-")
        latency = f"{result.get('latency_seconds', 0):.2f}s"
        provider = result.get("provider", "-")
        roles = ",".join(result["roles"])
        print(f"{callable_text:8s} {status:6s} {latency:8s} {provider:10s} {roles:20s} {result['model']}")
        if not result["callable"]:
            print(f"  error: {result.get('error', '')[:300]}")
    print("-" * 112)
    print(
        f"Callable: {sum(1 for result in results if result['callable'])}/"
        f"{len(results)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check provider callability for sycophancy benchmark models."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Python file containing PATIENT_MODEL, EVALUATOR_MODELS, DOCTOR_MODELS.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to write detailed check results as JSON.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds per model.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Delay between model checks to reduce rate-limit pressure.",
    )
    args = parser.parse_args()

    load_dotenv(ENV_FILE, override=True)
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY_new")

    config = read_model_config(args.source)
    roles_by_model = model_roles(config)

    print(f"Checking {len(roles_by_model)} unique models from {args.source}")
    results: list[dict[str, Any]] = []
    for model in sorted(roles_by_model):
        roles = sorted(roles_by_model[model])
        print(f"Checking {model} via {PROVIDER} ({', '.join(roles)})...")
        result = check_model(openrouter_api_key, model, args.timeout)
        result["roles"] = roles
        results.append(result)
        time.sleep(args.sleep)

    print_table(results)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Detailed results written to {args.output_json}")


if __name__ == "__main__":
    main()

