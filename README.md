# Prompt Library CLI

> Version control, testing, and multi-model execution for LLM prompts — with A/B testing, Claude-as-judge evaluation, run history, cost tracking, and PyPI distribution.

[![CI](https://github.com/muruganparamasivan-automind/prompt-library-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/muruganparamasivan-automind/prompt-library-cli/actions)
[![PyPI](https://img.shields.io/pypi/v/prompt-library-cli)](https://pypi.org/project/prompt-library-cli/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Models](https://img.shields.io/badge/models-Claude%20·%20GPT--4o%20·%20Gemini%20·%20Mistral%20·%20Ollama-orange)](#supported-models)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Install

```bash
pip install prompt-library-cli

# Or from source
git clone https://github.com/muruganparamasivan-automind/prompt-library-cli.git
cd prompt-library-cli && pip install -r requirements.txt
```

---

## Quick demo

```bash
# Import sample prompts
prompts import examples/sample_prompts.json

# List all prompts
prompts list

# Run a prompt with variable substitution
prompts run text-summarizer --vars '{"text": "AI is transforming software development...", "length": "2 sentences"}'

# Run same prompt on 3 models simultaneously
prompts run code-reviewer \
  --vars '{"language": "python", "code": "def fib(n): return fib(n-1)+fib(n-2)"}' \
  --models claude-opus-4-5,gpt-4o,gemini-1.5-pro

# Test a prompt against a test suite
prompts test text-summarizer examples/test_cases.json

# A/B compare two prompt variants
prompts compare prompt-v1,prompt-v2 examples/test_cases.json

# Show version history
prompts versions text-summarizer

# View diff between versions
prompts diff text-summarizer --version 1.0.0
```

---

## Commands

| Command | Description |
|---|---|
| `add <name>` | Add a new prompt (interactive or `--editor`) |
| `get <slug>` | Display a prompt with metadata |
| `list` | List all prompts with filters |
| `edit <slug>` | Edit in your `$EDITOR` with auto-versioning |
| `run <slug>` | Run prompt against any model(s) |
| `test <slug> <cases.json>` | Evaluate with AI judge |
| `compare <s1,s2> <cases>` | A/B test prompt variants |
| `versions <slug>` | Show full version history |
| `diff <slug>` | Diff between versions |
| `rollback <slug> <version>` | Roll back to a previous version |
| `stats <slug>` | Run statistics and quality scores |
| `export [file]` | Export all prompts to JSON/JSONL |
| `import <file>` | Import prompts from JSON/JSONL |
| `delete <slug>` | Soft delete (or `--hard` for permanent) |
| `models` | List all supported models with pricing |

---

## Supported models

| Provider | Models |
|---|---|
| **Anthropic** | claude-opus-4-5, claude-sonnet-4-6, claude-haiku-4-5 |
| **OpenAI** | gpt-4o, gpt-4o-mini, o1-mini |
| **Google** | gemini-1.5-pro, gemini-1.5-flash, gemini-2.0-flash |
| **Cohere** | command-r-plus, command-r |
| **Mistral** | mistral-large-latest, mistral-small-latest |
| **Ollama** | ollama/llama3.2, ollama/mistral, ollama/phi3, ollama/gemma2 |

---

## Prompt format

```python
from src.storage.store import PromptStore, Prompt

store = PromptStore()

# Create prompt with variables
prompt = Prompt(
    name="Code Reviewer",
    content="Review this {{language}} code:\n\n```{{language}}\n{{code}}\n```",
    system="You are a senior engineer. Be specific and actionable.",
    tags=["coding", "review"],
    category="coding",
    models=["claude-opus-4-5", "gpt-4o"],
)
store.save(prompt)

# Run it
from src.runners.runner import ModelRunner
runner = ModelRunner()
rendered, system = prompt.render({"language": "python", "code": "def fib(n): ..."})
result = runner.run(rendered, "claude-opus-4-5", system)
print(result.response)
print(f"Cost: ${result.cost_usd:.6f} | Latency: {result.latency_ms}ms")
```

---

## A/B Testing

Define test cases once, evaluate any number of prompt variants:

```json
[
  {
    "description": "Basic summarization test",
    "input_vars": {"text": "AI is transforming...", "length": "2 sentences"},
    "expected": "Concise summary covering AI transformation",
    "pass_threshold": 6.0
  }
]
```

```bash
prompts compare prompt-v1,prompt-v2,prompt-v3 test_cases.json --model claude-opus-4-5
```

Output:
```
┌─────────────────────────────────────────────┐
│             Prompt Comparison               │
├──────┬────────────┬────────┬───────────────┤
│ Rank │ Prompt     │ Score  │ Pass Rate     │
├──────┼────────────┼────────┼───────────────┤
│ 🥇   │ prompt-v2  │ 8.4/10 │ 94%           │
│ 🥈   │ prompt-v3  │ 7.8/10 │ 87%           │
│ 🥉   │ prompt-v1  │ 6.2/10 │ 71%           │
└──────┴────────────┴────────┴───────────────┘
Winner: prompt-v2
```

---

## Version control

Every edit is automatically snapshotted:

```bash
# Edit prompt (opens $EDITOR, auto-bumps patch version)
prompts edit my-prompt --bump minor --note "Improved instructions"

# View history
prompts versions my-prompt
# v1.2.0  2025-04-13  Improved instructions
# v1.1.0  2025-04-10  Added examples
# v1.0.0  2025-04-08  Initial version

# Diff current vs v1.0.0
prompts diff my-prompt --version 1.0.0

# Roll back
prompts rollback my-prompt 1.1.0
```

---

## Data stored

Everything lives in `~/.prompt-library/prompts.db` (SQLite):
- All prompts with full text and metadata
- Complete version history with diffs
- All run results (model, tokens, cost, latency, score)
- Test suite results for each version
- Quality scores from AI judge

---

## Publishing to PyPI

```bash
# Build
python -m build

# Test on TestPyPI first
twine upload --repository testpypi dist/*

# Publish to PyPI (requires PyPI account)
twine upload dist/*
```

Or use GitHub Actions: push a `v*` tag → automatically publishes to PyPI.

---

## Project structure

```
prompt-library-cli/
├── src/
│   ├── commands/
│   │   └── cli.py              # Typer CLI (15 commands)
│   ├── storage/
│   │   └── store.py            # SQLite store + version control
│   ├── runners/
│   │   └── runner.py           # Multi-model runner (parallel)
│   └── evaluators/
│       └── evaluator.py        # Claude-as-judge evaluation
├── examples/
│   ├── sample_prompts.json     # Ready-to-import prompt library
│   └── test_cases.json         # Example test suite
├── tests/
├── pyproject.toml              # PyPI packaging config
└── .github/workflows/ci.yml   # CI + auto-publish on tag
```

---

## Author

Built by [Murugan Paramasivan](https://github.com/muruganparamasivan-automind) — AI/Agentic AI Solution Leader

---

## License

MIT License
