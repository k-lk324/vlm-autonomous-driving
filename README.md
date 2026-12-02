# VLMs for Autonomous Driving

Research code developed as part of my diploma thesis at the School of Electrical and Computer Engineering, Aristotle University of Thessaloniki.

This project investigates the use of Vision-Language Models (VLMs) for high-level semantic perception and driving state prediction in a scaled autonomous vehicle.

## Overview

The framework classifies front-facing camera images into four driving state categories:

- `INTERSECTION`
- `ROUNDABOUT`
- `PARKING`
- `NONE` (lane keeping)

The research investigates:

- Prompt design and complexity.
- Structured model outputs.
- Confidence estimation and calibration.
- Image preprocessing and saliency-based representations.
- Two-pass inference and prediction refinement.
- Open-vocabulary object detection using YOLOE.
- Integration of semantic predictions into an existing finite state machine (FSM).

The experimental evaluation consists of two parts: offline evaluation on 214 annotated camera frames and vehicle experiments conducted using the autonomous vehicle of the VROOM student team.

## Repository Structure

```text
.
├── config.yaml             # Main framework configuration
├── limits.yaml             # API rate limits
├── main.py                 # Offline evaluation entry point
├── experiments/            # Experimental configurations
├── prompts/                # VLM prompt templates
├── scripts/                # Experiment execution and analysis tools
├── src/
│   ├── core/               # Prediction, preprocessing and evaluation
│   ├── detectors/          # YOLOE detection and classification baseline
│   └── llm/                # Model inference clients
├── tests/                  # Framework unit tests
├── docs/                   # Additional documentation
└── vehicle_integration/    # Vehicle-side implementation
```

## Inference Backends

| Backend | Configuration key | Evaluated in thesis |
|---|---|---|
| Google Gemini | `gemini` | Yes |
| Gemma via Ollama | `ollama` | Yes |
| YOLOE classification baseline | `yoloe_baseline` | Yes |
| llama.cpp | `llama_cpp` | No |
| Groq | `groq` | No |
| OpenCode Zen | `opencode_zen` | No |

The additional inference backends are retained for experimentation and future extensions. They were not validated as part of the final thesis evaluation. Multimodal support in the llama.cpp client remains incomplete.

## Installation

From the repository root, create a Python virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Add the API credentials required by the selected inference backend.

For Ollama-based inference, a running Ollama instance and the corresponding model are required.

YOLOE experiments require the model weights specified in `config.yaml`. Model weights are not included in the repository.

## Offline Evaluation

The framework is configured through `config.yaml`, which controls the inference backend, model parameters, prompt version, structured output format, image preprocessing, object detection and second-pass refinement.

Run an individual evaluation:

```bash
python main.py
```

Resume an interrupted evaluation using the same configuration:

```bash
python main.py --resume runs/run_YYYYMMDD_HHMM
```

Run a specific experiment group:

```bash
python scripts/run_experiments.py \
    -e experiments/experiments_4_1_1_prompt_complexity.yaml
```

Validate experimental configurations without executing inference:

```bash
python scripts/run_experiments.py --dry-run
```

Evaluation outputs include frame-level predictions, classification metrics, confusion matrices, latency measurements and confidence calibration metrics where applicable.

## Dataset and Results

The original 214-frame evaluation dataset and experimental run outputs are not included in this repository.

The framework can be used with a custom dataset by specifying the image directory and ground-truth CSV file in `config.yaml`:

```yaml
paths:
  image_dir: "data/vlm_evaluation_set/"
  ground_truth: "data/vlm_evaluation_set/ground_truth_labels.csv"
```

The ground-truth CSV associates image filenames with their corresponding driving states. Multiple acceptable states can be specified using semicolon-separated labels for ambiguous frames.

Experiments using visual prompting also require the corresponding reference images and bounding box annotations.

The experimental configurations used throughout the offline evaluation are available in `experiments/`.

## Vehicle Integration

The framework was integrated into the existing VROOM autonomous vehicle architecture to evaluate the effect of VLM-based semantic perception on driving state selection.

The vehicle-side implementation includes:

- Remote VLM inference and temporal stabilization.
- Onboard YOLOE object detection.
- Hybrid FSM integration.
- Experimental setup management.
- Telemetry collection and experiment evaluation.

The remote inference server can be started using:

```bash
python scripts/api_server.py --host 127.0.0.1 --port 8000
```

For communication with the vehicle, the server must be reachable over the local network. The API does not implement authentication and is intended for use within a trusted network.

Further details are available in:

- [Vehicle integration](vehicle_integration/README.md)
- [FSM integration methodology](vehicle_integration/fsm_integration.md)

The complete VROOM software stack is private and is not included in this repository. Therefore, the vehicle-side implementation is provided as an integration reference rather than a standalone application.

## Testing

Run the offline framework's unit tests:

```bash
python -m pytest
```

## Scope and Limitations

This repository is a research artifact developed for experimental evaluation on a scaled autonomous vehicle. It is not intended for deployment in full-scale autonomous vehicles or safety-critical applications./