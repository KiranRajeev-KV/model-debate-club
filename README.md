# LLM Argument Arena

A local CLI experiment runner that pits Ollama models against each other in argument generation and judging.

## Installation

```bash
# Install dependencies
uv sync
```

## Required Models

Pull the models you want to use:

```bash
ollama pull deepseek-r1:8b
ollama pull qwen3:8b-q4_K_M
ollama pull qwen3.5:4b-q4_K_M
```

## Usage

```bash
uv run arena run "Should AI-generated code be allowed in production systems?"

See [Questions.md](Questions.md) for more debate prompts.
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--models` | `deepseek-r1:8b,qwen3:8b-q4_K_M,qwen3.5:4b-q4_K_M` | Comma-separated model list |
| `--base-url` | `http://localhost:11434` | Ollama API base URL |
| `--out` | `runs` | Output directory |
| `--num-ctx` | `4096` | Context window size |
| `--argument-temperature` | `0.7` | Temperature for argument generation |
| `--judge-temperature` | `0.0` | Temperature for judging |
| `--max-retries` | `2` | JSON repair retries |
| `--timeout` | `600` | HTTP timeout per request |
| `--resume` | — | Resume a partial run |

## Design

### Two-Pass Lazy-Loading

1. **Pass 1 (Argument Generation):** Each model is loaded one at a time, generates an argument, then unloads (`keep_alive: 0`).
2. **Pass 2 (Judging):** Each model is loaded one at a time, judges the other models' arguments, then unloads.

Models are never loaded concurrently — this reduces memory pressure on machines that cannot keep multiple large models in VRAM simultaneously.

### Scoring

| Score | Meaning |
|---|---|
| `1` | Strong argument |
| `0` | Mixed / acceptable |
| `-1` | Weak argument |

Each model's **received score** is the sum of scores given to it by other judges. Models are ranked by received score descending, with tie-breaking by average received score, then model name.

### Output

Each run creates a timestamped directory under `runs/`:

```
runs/<timestamp>-<uuid>/
  topic.txt
  config.json
  arguments.json
  judgments.json
  scores.json
  report.md
  raw/
```

## Troubleshooting

### Ollama not running

```
Error: Ollama is not reachable at http://localhost:11434
```

Start Ollama:

```bash
ollama serve
```

### Model not found

```
Error: Model '...' not found. Pull it with: ollama pull <model>
```

### Slow first token

Each request sends `keep_alive: 0`, so models unload after each response. The first generation on each model will load it from disk, which can take 10–30s depending on hardware.

### Invalid JSON

If a model returns malformed JSON, the runner retries with a stricter repair prompt. After `--max-retries` (default 2) failures, the model is skipped and the run continues.

### Memory pressure

All requests use `keep_alive: 0` so models unload after every generation. Models are called serially so only one model is in VRAM at a time.

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | At least one argument and one judgment succeeded |
| `0` | Arguments succeeded but no judgments completed (partial success) |
| `1` | Complete failure: no arguments or judgments produced |
| `1` | Ollama unreachable or invalid usage |

## Tests

```bash
uv run pytest
```
