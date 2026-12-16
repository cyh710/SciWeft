"""Check an OpenAI-compatible LLM endpoint without sending project questions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests
from dotenv import dotenv_values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path, default=Path(".env"))
    args = parser.parse_args()
    values = {**dotenv_values(args.env), **os.environ}
    base = (values.get("LLM_BASE_URL") or "").rstrip("/")
    key = values.get("LLM_API_KEY") or ""
    model = values.get("LLM_MODEL") or ""
    if not base or not key or not model:
        print("Missing LLM_BASE_URL, LLM_API_KEY or LLM_MODEL")
        return 2
    try:
        response = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
        print(f"endpoint={base} model={model} http={response.status_code}")
        if not response.ok:
            print(response.text[:240])
            return 1
        ids = [item.get("id", "") for item in response.json().get("data", [])]
        print("available_models=" + ",".join(ids[:20]))
        if ids and model not in ids:
            print("warning=model is not listed by the endpoint")
        return 0
    except requests.RequestException as exc:
        print(f"request_failed={type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
