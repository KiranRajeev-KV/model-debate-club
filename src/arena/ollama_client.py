from __future__ import annotations

import json
import time
from typing import Any

import httpx
from pydantic import BaseModel


class GenerateResponse(BaseModel):
    model: str
    response: str
    done: bool
    done_reason: str | None = None
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    error: str | None = None


class OllamaClient:
    def __init__(self, base_url: str, timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _build_url(self) -> str:
        return f"{self.base_url}/api/generate"

    def generate(
        self,
        model: str,
        system: str,
        prompt: str,
        format_schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: int | str = 0,
    ) -> GenerateResponse:
        body: dict[str, Any] = {
            "model": model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "think": False,
        }
        if format_schema is not None:
            body["format"] = format_schema
        if options is not None:
            body["options"] = options

        start = time.monotonic()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self._build_url(), json=body)
            elapsed = time.monotonic() - start
        except httpx.ConnectError:
            raise ConnectionError(
                f"Ollama is not reachable at {self.base_url}. "
                "Start it with `ollama serve` or ensure the service is running."
            )
        except httpx.TimeoutException:
            raise TimeoutError(
                f"Request to {model} timed out after {self.timeout}s."
            )

        try:
            resp.raise_for_status()
            raw = resp.json()
        except httpx.HTTPStatusError:
            elapsed = time.monotonic() - start
            return GenerateResponse(
                model=model,
                response="",
                done=False,
                error=f"HTTP {resp.status_code}: {resp.text[:500]}",
                total_duration=int((elapsed * 1_000_000_000)),
            )
        except json.JSONDecodeError:
            elapsed = time.monotonic() - start
            return GenerateResponse(
                model=model,
                response="",
                done=False,
                error=f"Non-JSON response: {resp.text[:500]}",
                total_duration=int((elapsed * 1_000_000_000)),
            )

        if "error" in raw and raw["error"]:
            err_msg = raw["error"]
            if "not found" in err_msg.lower():
                raise RuntimeError(
                    f"Model '{model}' not found. Pull it with: ollama pull {model}"
                )
            return GenerateResponse(
                model=model,
                response="",
                done=False,
                error=err_msg,
                total_duration=int((elapsed * 1_000_000_000)),
            )

        return GenerateResponse(
            model=raw.get("model", model),
            response=raw.get("response", ""),
            done=raw.get("done", False),
            done_reason=raw.get("done_reason"),
            total_duration=raw.get("total_duration"),
            load_duration=raw.get("load_duration"),
            prompt_eval_count=raw.get("prompt_eval_count"),
            eval_count=raw.get("eval_count"),
        )
