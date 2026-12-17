#!/usr/bin/env python3
"""Make one streaming NVIDIA API request using NVIDIA_API_KEY from the environment.

From your repository root:
  uv run --no-dev --env-file .env --with openai python test_nvidia_api.py

Shorter connectivity check:
  uv run --no-dev --env-file .env --with openai python test_nvidia_api.py --no-thinking --max-tokens 256

The OpenAI Python SDK is used as an HTTP client for NVIDIA's endpoint.
This script never calls OpenAI's API and never prints the API key.
"""

import argparse
import os
import sys
import time

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError


def main() -> int:
    parser = argparse.ArgumentParser(description="Test one NVIDIA Nemotron streaming API call.")
    parser.add_argument("--no-thinking", action="store_true", help="Disable reasoning for a shorter connectivity check")
    parser.add_argument("--max-tokens", type=int, default=16384)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key in {"$NVIDIA_API_KEY", "${NVIDIA_API_KEY}"}:
        print("ERROR: NVIDIA_API_KEY is missing or is a placeholder.", file=sys.stderr)
        print("Load your .env with: uv run --no-dev --env-file .env --with openai python test_nvidia_api.py", file=sys.stderr)
        return 1

    base_url = "https://integrate.api.nvidia.com/v1"
    model = "nvidia/nemotron-3-ultra-550b-a55b"
    print(f"Endpoint: {base_url}\nModel: {model}")
    print(f"Thinking: {not args.no_thinking}; max_tokens: {args.max_tokens}")
    print("Sending one request; waiting for streamed output...", flush=True)

    started = time.perf_counter()
    answer = []
    saw_reasoning = False
    finish_reason = None
    try:
        with OpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=0) as client:
            with client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Write a limerick about the wonders of GPU computing."}],
                temperature=1,
                top_p=0.95,
                max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": not args.no_thinking}},
                stream=True,
            ) as stream:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if getattr(choice.delta, "reasoning_content", None) and not saw_reasoning:
                        saw_reasoning = True
                        print("[Receiving reasoning; waiting for the final answer...]", flush=True)
                    if choice.delta.content:
                        answer.append(choice.delta.content)
                        print(choice.delta.content, end="", flush=True)
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
    except APITimeoutError:
        print("\nERROR: The request timed out. Try the --no-thinking check or try again later.", file=sys.stderr)
        return 1
    except APIConnectionError:
        print("\nERROR: Could not connect to NVIDIA. Check your network, proxy, or VPN.", file=sys.stderr)
        return 1
    except APIStatusError as exc:
        print(f"\nERROR: HTTP {exc.status_code}\n{str(exc).replace(api_key, '[REDACTED]')}", file=sys.stderr)
        return 1
    except OpenAIError as exc:
        print(f"\nERROR: {type(exc).__name__}: {str(exc).replace(api_key, '[REDACTED]')}", file=sys.stderr)
        return 1

    print(f"\n\nElapsed: {time.perf_counter() - started:.1f}s; finish_reason: {finish_reason}")
    if finish_reason == "length":
        print("PARTIAL: NVIDIA responded, but generation reached max_tokens. Try --no-thinking for a short test.")
        return 2
    if not "".join(answer).strip():
        print("INCOMPLETE: No final answer text was returned. Try --no-thinking to isolate connectivity.")
        return 2
    print("SUCCESS: NVIDIA returned answer text through the streaming API.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130)



