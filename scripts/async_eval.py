"""Asynchronous batch evaluation over a live ACM-ICL inference service.

Fans out a benchmark JSONL file against ``POST /v1/generate`` using a bounded
``asyncio.Semaphore`` so the server stays under a configurable concurrency
budget. Results are streamed back to a JSONL file; failures are retried with
exponential backoff.

Example::

    python scripts/async_eval.py \\
        --input data/trajectories_eval.jsonl \\
        --output outputs/async_eval_out.jsonl \\
        --endpoint http://localhost:8000/v1/generate \\
        --role solver --concurrency 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - optional dep
    httpx = None  # type: ignore


async def _one(
    client: "httpx.AsyncClient",
    endpoint: str,
    prompt: str,
    role: str | None,
    max_tokens: int,
    temperature: float,
    retries: int,
    sem: asyncio.Semaphore,
) -> dict:
    payload = {
        "prompts": [prompt],
        "role": role,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    delay = 0.5
    async with sem:
        for attempt in range(retries + 1):
            try:
                r = await client.post(endpoint, json=payload, timeout=60.0)
                r.raise_for_status()
                return r.json()
            except Exception as exc:
                if attempt == retries:
                    return {"error": str(exc), "outputs": [""]}
                await asyncio.sleep(delay)
                delay *= 2


async def _run(args: argparse.Namespace) -> None:
    if httpx is None:
        print("httpx is required: pip install httpx", file=sys.stderr)
        sys.exit(2)

    inp = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    prompts: list[str] = []
    with inp.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(obj["prompt"] if "prompt" in obj else obj["question"])

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()

    async with httpx.AsyncClient() as client:
        tasks = [
            _one(client, args.endpoint, p, args.role, args.max_tokens,
                 args.temperature, args.retries, sem)
            for p in prompts
        ]
        results = await asyncio.gather(*tasks)

    elapsed = time.perf_counter() - t0
    with out.open("w") as fh:
        for p, r in zip(prompts, results):
            fh.write(json.dumps({"prompt": p, "response": r}) + "\n")

    failed = sum(1 for r in results if "error" in r)
    print(
        f"done: {len(results)} requests · failed={failed} · "
        f"elapsed={elapsed:.1f}s · throughput={len(results) / elapsed:.1f} req/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", default="http://localhost:8000/v1/generate")
    parser.add_argument("--role", default=None, choices=[None, "solver", "skeptic", "verifier", "judge"])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--retries", type=int, default=3)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
