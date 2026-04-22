"""
Multi-Model Runner
Execute prompts against Claude, GPT-4o, Gemini, Cohere, Mistral, Ollama.
Supports parallel A/B testing, streaming, and automatic cost tracking.
"""

import time
import os
import asyncio
from typing import Optional, AsyncGenerator
from dataclasses import dataclass
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_CONFIGS = {
    # Anthropic Claude
    "claude-opus-4-5":           {"provider": "anthropic", "input_price": 15.00, "output_price": 75.00},
    "claude-sonnet-4-6":         {"provider": "anthropic", "input_price": 3.00,  "output_price": 15.00},
    "claude-haiku-4-5-20251001": {"provider": "anthropic", "input_price": 0.80,  "output_price": 4.00},
    # OpenAI
    "gpt-4o":                    {"provider": "openai",    "input_price": 5.00,  "output_price": 15.00},
    "gpt-4o-mini":               {"provider": "openai",    "input_price": 0.15,  "output_price": 0.60},
    "o1-mini":                   {"provider": "openai",    "input_price": 3.00,  "output_price": 12.00},
    # Google
    "gemini-1.5-pro":            {"provider": "google",    "input_price": 3.50,  "output_price": 10.50},
    "gemini-1.5-flash":          {"provider": "google",    "input_price": 0.075, "output_price": 0.30},
    "gemini-2.0-flash":          {"provider": "google",    "input_price": 0.10,  "output_price": 0.40},
    # Cohere
    "command-r-plus":            {"provider": "cohere",    "input_price": 3.00,  "output_price": 15.00},
    "command-r":                 {"provider": "cohere",    "input_price": 0.50,  "output_price": 1.50},
    # Mistral
    "mistral-large-latest":      {"provider": "mistral",   "input_price": 8.00,  "output_price": 24.00},
    "mistral-small-latest":      {"provider": "mistral",   "input_price": 2.00,  "output_price": 6.00},
    # Ollama (local, free)
    "ollama/llama3.2":           {"provider": "ollama",    "input_price": 0,     "output_price": 0},
    "ollama/mistral":            {"provider": "ollama",    "input_price": 0,     "output_price": 0},
    "ollama/phi3":               {"provider": "ollama",    "input_price": 0,     "output_price": 0},
    "ollama/gemma2":             {"provider": "ollama",    "input_price": 0,     "output_price": 0},
}


@dataclass
class RunResult:
    model: str
    provider: str
    response: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float
    success: bool
    error: Optional[str] = None
    finish_reason: str = "stop"


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    cfg = MODEL_CONFIGS.get(model, {"input_price": 5.0, "output_price": 15.0})
    return round((input_tokens * cfg["input_price"] + output_tokens * cfg["output_price"]) / 1_000_000, 8)


class ModelRunner:
    def run(
        self,
        content: str,
        model: str = "claude-opus-4-5",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 1.0,
        timeout: int = 60,
    ) -> RunResult:
        """Run a prompt against a single model."""
        cfg = MODEL_CONFIGS.get(model, {})
        provider = cfg.get("provider", self._detect_provider(model))

        t0 = time.time()
        try:
            if provider == "anthropic":
                result = self._run_anthropic(content, model, system, max_tokens, temperature)
            elif provider == "openai":
                result = self._run_openai(content, model, system, max_tokens, temperature)
            elif provider == "google":
                result = self._run_google(content, model, system, max_tokens, temperature)
            elif provider == "cohere":
                result = self._run_cohere(content, model, max_tokens, temperature)
            elif provider == "mistral":
                result = self._run_mistral(content, model, system, max_tokens, temperature)
            elif provider == "ollama":
                result = self._run_ollama(content, model.replace("ollama/", ""), system, max_tokens)
            else:
                raise ValueError(f"Unknown provider for model: {model}")

            latency = int((time.time() - t0) * 1000)
            cost = estimate_cost(model, result["input_tokens"], result["output_tokens"])

            return RunResult(
                model=model, provider=provider,
                response=result["response"],
                input_tokens=result["input_tokens"],
                output_tokens=result["output_tokens"],
                latency_ms=latency, cost_usd=cost,
                success=True,
            )
        except Exception as e:
            latency = int((time.time() - t0) * 1000)
            logger.error(f"Run failed [{model}]: {e}")
            return RunResult(
                model=model, provider=provider,
                response="", input_tokens=0, output_tokens=0,
                latency_ms=latency, cost_usd=0,
                success=False, error=str(e),
            )

    def run_parallel(
        self,
        content: str,
        models: list[str],
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 1.0,
    ) -> list[RunResult]:
        """Run same prompt across multiple models concurrently."""
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as executor:
            futures = {executor.submit(self.run, content, m, system, max_tokens, temperature): m for m in models}
            results = []
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        return sorted(results, key=lambda r: models.index(r.model))

    def _run_anthropic(self, content: str, model: str, system: str, max_tokens: int, temperature: float) -> dict:
        import anthropic
        client = anthropic.Anthropic()
        kwargs = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
        if system:
            kwargs["system"] = system
        # Only pass temperature if supported (not o1 models)
        if "o1" not in model:
            kwargs["temperature"] = temperature
        response = client.messages.create(**kwargs)
        return {
            "response": response.content[0].text,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }

    def _run_openai(self, content: str, model: str, system: str, max_tokens: int, temperature: float) -> dict:
        import httpx
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        body = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if "o1" not in model:
            body["temperature"] = temperature

        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}",
                     "Content-Type": "application/json"},
            json=body, timeout=60,
        )
        data = resp.json()
        if "error" in data:
            raise ValueError(data["error"]["message"])
        usage = data.get("usage", {})
        return {
            "response": data["choices"][0]["message"]["content"],
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }

    def _run_google(self, content: str, model: str, system: str, max_tokens: int, temperature: float) -> dict:
        import httpx
        parts = []
        if system:
            parts.append({"text": f"System: {system}\n\n"})
        parts.append({"text": content})

        api_model = model.replace(".", "-")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{api_model}:generateContent?key={os.getenv('GOOGLE_API_KEY', '')}"
        resp = httpx.post(url, json={
            "contents": [{"parts": parts}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}
        }, timeout=60)
        data = resp.json()
        if "error" in data:
            raise ValueError(data["error"]["message"])
        usage = data.get("usageMetadata", {})
        return {
            "response": data["candidates"][0]["content"]["parts"][0]["text"],
            "input_tokens": usage.get("promptTokenCount", 0),
            "output_tokens": usage.get("candidatesTokenCount", 0),
        }

    def _run_cohere(self, content: str, model: str, max_tokens: int, temperature: float) -> dict:
        import httpx
        resp = httpx.post(
            "https://api.cohere.com/v2/chat",
            headers={"Authorization": f"Bearer {os.getenv('COHERE_API_KEY', '')}",
                     "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": content}],
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=60,
        )
        data = resp.json()
        if "message" in data and "error" in str(data.get("message", "")):
            raise ValueError(str(data["message"]))
        usage = data.get("usage", {}).get("tokens", {})
        return {
            "response": data["message"]["content"][0]["text"],
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }

    def _run_mistral(self, content: str, model: str, system: str, max_tokens: int, temperature: float) -> dict:
        import httpx
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        resp = httpx.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('MISTRAL_API_KEY', '')}",
                     "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            timeout=60,
        )
        data = resp.json()
        if "error" in data:
            raise ValueError(data["error"]["message"])
        usage = data.get("usage", {})
        return {
            "response": data["choices"][0]["message"]["content"],
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }

    def _run_ollama(self, content: str, model: str, system: str, max_tokens: int) -> dict:
        import httpx
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        resp = httpx.post(f"{ollama_url}/api/chat",
            json={"model": model, "messages": messages, "stream": False,
                  "options": {"num_predict": max_tokens}},
            timeout=120,
        )
        data = resp.json()
        msg = data.get("message", {})
        return {
            "response": msg.get("content", ""),
            "input_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0),
        }

    def _detect_provider(self, model: str) -> str:
        m = model.lower()
        if "claude" in m: return "anthropic"
        if "gpt" in m or "o1" in m or "o3" in m: return "openai"
        if "gemini" in m: return "google"
        if "command" in m: return "cohere"
        if "mistral" in m or "mixtral" in m: return "mistral"
        if m.startswith("ollama"): return "ollama"
        return "unknown"
