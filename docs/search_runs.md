# Search Engine for Experiment Runs (`scripts/search_runs.py`)

The `scripts/search_runs.py` utility is a command-line search engine for searching, filtering, comparing, and inspecting experiment runs stored in the `runs/` directory.

---

## 1. Quick Start Examples

### Search by Model Name
```bash
# Search for runs using the gemma4:e4b model
python scripts/search_runs.py "model: gemma4:e4b"

# Search for Qwen models
python scripts/search_runs.py "model: qwen3.5"

# Search for Groq or OpenCode Zen models
python scripts/search_runs.py "model: groq"
python scripts/search_runs.py "model: mimo-v2.5-free"
```

### Search by Metric Thresholds
```bash
# Search for runs with accuracy greater than 50%
python scripts/search_runs.py "acc > 0.50"

# Combine accuracy and weighted F1-score filters
python scripts/search_runs.py "acc >= 0.48 f1 > 0.45"

# Filter by latency and error count
python scripts/search_runs.py "latency < 3500 errors == 0"
```

### Search by Pipeline Features & LLM Provider
```bash
# Search for runs where YOLO object detection was enabled
python scripts/search_runs.py "yolo: true"

# Search for runs using image stitching or saliency preprocessing
python scripts/search_runs.py "stitch: true"
python scripts/search_runs.py "saliency: true"

# Filter by active LLM provider
python scripts/search_runs.py "llm: ollama"
python scripts/search_runs.py "llm: gemini"
```

---

## 2. Field-Based Filters & Query Syntax

The query parser supports key-value filters (`key: value` or `key=value`), numeric comparison operators (`>`, `>=`, `<`, `<=`, `==`), and free text matching.

| Key | Description | Example |
| :--- | :--- | :--- |
| `model:` / `model_name:` | Substring match on model name | `"model: gemma4:e4b"` |
| `llm:` / `provider:` | Active LLM client (`ollama`, `gemini`, `groq`, `opencode_zen`, `llama_cpp`) | `"llm: groq"` |
| `yolo:` | Filter by YOLO detection status (`true` / `false`) | `"yolo: true"` |
| `stitch:` | Filter by stitched composite preprocessing (`true` / `false`) | `"stitch: true"` |
| `saliency:` | Filter by saliency map preprocessing (`true` / `false`) | `"saliency: true"` |
| `crop:` | Filter by cropped preprocessing (`true` / `false`) | `"crop: true"` |
| `prompt:` | Substring match on base prompt template | `"prompt: small_prompt.txt"` |
| `date:` / `run:` | Substring match on run timestamp directory | `"date: 20260721"` |
| `acc` / `accuracy` | Filter by raw accuracy | `"acc > 0.50"` |
| `f1` / `weighted_f1` | Filter by weighted F1-score | `"f1 >= 0.45"` |
| `latency` / `avg_latency` | Filter by average net latency in milliseconds | `"latency < 3500"` |
| `errors` | Filter by total prediction error count | `"errors == 0"` |

---

## 3. Sorting & Output Control

You can sort and format search results using CLI arguments:

```bash
# Sort by F1-score in descending order (highest first)
python scripts/search_runs.py "yolo: true" --sort f1 --order desc

# Sort by latency in ascending order (fastest first)
python scripts/search_runs.py "acc > 0.45" --sort latency --order asc

# Display top 5 runs
python scripts/search_runs.py "model: qwen3.5" --limit 5

# Export matching runs as a GitHub Markdown table
python scripts/search_runs.py "acc > 0.45" --md

# Export matching runs as raw JSON
python scripts/search_runs.py "model: gemma4:e4b" --json
```

---

## 4. Detailed Run Inspector Mode (`-d <run_id>`)

To inspect a complete breakdown of a specific experiment run (including per-class precision, recall, F1-scores, and support for `INTERSECTION`, `NONE`, `PARKING`, and `ROUNDABOUT`), pass `-d` or `--details`:

```bash
python scripts/search_runs.py -d run_20260722_1333
```

### Example Inspector Output:
```text
=====================================================================================
 DETAILED RUN INSPECTOR: run_20260722_1333
 Directory: runs/run_20260722_1333
=====================================================================================

[CONFIGURATION]
 Active LLM     : gemini
 Model Name     : gemini-3.1-flash-lite
 YOLO Enabled   : True
 Preprocessing  : Raw=True, Saliency=False, Crop=False, Stitch=False
 Base Prompt    : small_prompt.txt

[PERFORMANCE METRICS]
 Raw Accuracy   : 0.6916 (69.16%)
 Valid Accuracy : 0.6916
 Weighted F1    : 0.6843
 Macro F1       : 0.6952
 Total Samples  : 214
 Error Count    : 0 (Error Rate: 0.00%)
 Avg Latency    : 3321.11 ms (3.321 s)

[PER-CLASS BREAKDOWN]
CLASS           | PRECISION  | RECALL     | F1-SCORE   | SUPPORT
------------------------------------------------------------
INTERSECTION    | 0.6304     | 0.4531     | 0.5273     | 64
NONE            | 0.6286     | 0.8800     | 0.7333     | 50
PARKING         | 0.6721     | 0.8200     | 0.7387     | 50
ROUNDABOUT      | 0.9189     | 0.6800     | 0.7816     | 50
=====================================================================================
```
