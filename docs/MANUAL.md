# Semantic Driving Pipeline: Comprehensive System & User Manual

## Executive Summary & System Overview

The **Semantic Driving Pipeline** is a modular, Vision-Language Model (VLM) frame-by-frame perception and reasoning system designed for Advanced Driver Assistance Systems (ADAS). It evaluates front-facing vehicle camera feeds and classifies driving scenarios into discrete, tactical vehicle states:
* `INTERSECTION`: Open junction, breaking/crossing lane boundaries, stop signs, or traffic lights.
* `ROUNDABOUT`: Circular roundabout signage or painted road surface circles.
* `PARKING`: Blue square "P" signage or designated parking bays.
* `NONE`: Standard lane keeping or driving scenarios that do not match the specific visual triggers above.

The pipeline combines classical/deep computer vision preprocessing (**OpenCV**, **YOLOE Object Detection**, **Spectral Residual Saliency**, and **mid-ground spatial cropping**) with state-of-the-art cloud and local edge VLMs (**Gemini**, **Ollama**, **llama-cpp-python**, **Groq**, and **OpenCode Zen**).

```mermaid
flowchart TD
    A[Raw Input Frame / OpenCV Image] --> B[Hood Cropping & Preprocessing]
    B --> C1[Resized / Cropped / Salient Images]
    B --> C2[YOLOE Object Detector]
    
    C2 --> D1[Text Prompting Detections]
    C2 --> D2[Visual Prompting Detections]
    D1 --> E[Spatial Tagging & Trigger Mapping]
    D2 --> E
    
    C1 --> F[Prompt Builder]
    E --> F
    F --> G[Constructed Prompt & Multi-Panel Layout]
    
    G --> H[Active VLM Client]
    H --> I[Raw JSON Output]
    I --> J[Pydantic Schema Validation & Fallback Parser]
    J --> K[Final State Prediction + Latency Metric]
```

---

## 1. Repository Directory Structure

```text
thesis-project/
├── .env                              # API secrets (GEMINI_API_KEY, GROQ_API_KEY, etc.)
├── .gitignore                        # Git ignore specifications
├── MANUAL.md                         # This comprehensive manual
├── README.md                         # Quickstart overview
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Build configuration
├── config.yaml                       # Central system configuration
├── experiments.yaml                  # Queue/Grid search definition for parameter sweeps
├── limits.yaml                       # Rate limits and execution constraints
├── main.py                           # Batch evaluation entry point
│
├── data/                             # Dataset storage (READ-ONLY)
│   ├── ground_truth_labels.csv       # Frame ground truth annotations
│   └── vlm_evaluation_set/           # Evaluation dataset folders (intersection, parking, roundabout, none)
│
├── docs/                             # Project documentation
│   ├── architecture.md               # Pipeline architecture diagram & lifecycle description
│   ├── search_runs.md                # Usage guide for search_runs.py script
│   ├── setup_guide.md                # Setup, GGUF downloading, and parameter sweep guide
│   └── thesis_experimental_conclusions.md # Benchmark results across 32 runs & controlled ablations
│
├── logs/                             # System execution logs
│   ├── raw_predictions.jsonl         # Append-only log of raw LLM JSON outputs and latencies
│   └── inspected_inputs/             # Preprocessed preview images generated during client testing
│
├── prompts/                          # VLM text prompt templates
│   ├── base_prompt.txt               # Primary single-pass system prompt
│   ├── refinement_prompt.txt         # Focused second-pass candidate state prompt
│   └── small_prompt.txt              # Compact prompt variant for small context windows
│
├── runs/                             # Experiment run output artifacts
│   └── run_YYYYMMDD_HHMM/            # Timestamped experiment output folder
│       ├── config_backup.yaml        # Exact snapshot of configuration used for the run
│       ├── predictions.json          # Frame-by-frame predictions, ground truth, and latencies
│       ├── metrics.txt               # Precision, recall, F1, accuracy, and error rates
│       ├── confidence_metrics.txt    # Confidence calibration, ECE, error-association, and hallucination metrics (if confidence enabled)
│       ├── confusion_matrix.png      # Overall confusion matrix heatmap
│       ├── confusion_matrix_pass1.png# Pass 1 confusion matrix heatmap (if 2-pass enabled)
│       ├── confusion_matrix_pass2.png# Pass 2 confusion matrix heatmap (if 2-pass enabled)
│       ├── calibration_curve.png     # Reliability diagram & confidence distribution (if confidence enabled)
│       └── calibration_curve_pass1.png# Pass 1 reliability diagram (if 2-pass enabled & confidence present)
│
├── scripts/                          # Experimentation & analysis utilities
│   ├── parameter_sweep.py            # Scheduler for sequential grid searches & CLI queue sweeps
│   ├── search_runs.py                # Query engine for searching and filtering past experiment runs
│   ├── compare_passes.py             # Utility for comparing 1-pass vs 2-pass VLM performance
│   └── test_llm_clients.py           # GUI/disk preview tool for testing LLM client outputs
│
├── src/                              # Core pipeline package
│   ├── __init__.py                   # Package exports
│   ├── core/                         # Core components
│   │   ├── evaluation/               # Modular evaluation package
│   │   │   ├── classification.py     # Multi-class classification report & latency metrics
│   │   │   ├── confidence.py         # Calibration error (ECE, MCE), Brier score, point-biserial correlation, hallucination rates
│   │   │   ├── plots.py              # Confusion matrix heatmaps & calibration curve diagrams
│   │   │   └── evaluator.py          # Batch evaluation orchestrator
│   │   ├── evaluator.py              # Backward-compatibility facade
│   │   ├── predictor.py              # Single-frame pipeline orchestrator
│   │   ├── prompt_builder.py         # Prompt assembly with layout and schema rules
│   │   ├── data_loader.py            # Dataset loader for evaluation frames
│   │   └── schema.py                 # Pydantic schemas (ADASPrediction, DetectedElement)
│   ├── detectors/                    # Vision and object detection backends
│   │   ├── yolo_detector.py          # Open-vocabulary text and visual template YOLOE detector
│   │   └── yoloe_baseline.py         # YOLOE decision tree baseline
│   └── llm/                          # Unified VLM provider clients
│       ├── __init__.py               # Client registry
│       ├── base_llm.py               # Abstract base class (BaseLLMClient)
│       ├── gemini_client.py          # Google Gemini VLM client
│       ├── ollama_client.py          # Local Ollama HTTP API client
│       ├── llama_cpp_client.py       # llama-cpp-python GGUF client
│       ├── groq_client.py            # Groq Cloud API client
│       └── opencode_zen_client.py    # OpenCode Zen API client
│
└── tests/                            # Unit test suite
    ├── test_evaluator.py
    ├── test_gemini_client.py
    ├── test_new_llm_clients.py
    ├── test_preprocessor.py
    ├── test_prompt_builder.py
    ├── test_schema.py
    ├── test_trigger_mapper.py
    └── test_yolo.py
```

---

## 2. Core Architectural Components

### 2.1 Predictor (`src/predictor.py`)
The `SemanticDrivingPredictor` class is the main entry point for single-frame processing.
* **Function signature**: `predict(frame: np.ndarray, frame_id: str) -> Tuple[str, float]`
* **Lifecycle**:
  1. Applies bottom hood cropping (`crop_bottom_percentage`).
  2. Runs image through `Preprocessor` to produce single or multi-panel images.
  3. Executes `YoloDetector` (text and/or visual prompting).
  4. Formats detections with spatial tags via `map_detections_to_triggers`.
  5. Assembles final prompt via `PromptBuilder`.
  6. Submits prompt and image(s) to `active_llm` client, measuring net execution latency (excluding intentional sleep/rate-limit pauses).
  7. Validates response via `ADASPrediction` Pydantic model with regex fallback recovery.
  8. Executes optional second-pass refinement if enabled and triggered.
  9. Appends log entry to `logs/raw_predictions.jsonl`.

### 2.2 Preprocessor (`src/preprocessor.py`)
Applies configurable visual transformations to input frames:
* **Target Size**: Resizes frame preserving aspect ratio (`utils.resize_image_aspect_ratio`).
* **Raw Image**: Retains original RGB image.
* **Spectral Residual Saliency**: Computes `cv2.saliency.StaticSaliencySpectralResidual_create()` to isolate high-contrast features.
* **Mid-Ground Cropping**: Extracts center crop (middle 50% region) to focus on road horizon and distant signage.
* **Frame Stitching**: Stitches multiple views horizontally into a single composite frame if `stitch_frames: true`.

### 2.3 Object Detection & Spatial Tagging (`src/detectors/yolo_detector.py` & `src/trigger_mapper.py`)
Uses open-vocabulary **YOLOE** (`yoloe-26s-seg.pt`):
* **Text Prompting**: Open-vocabulary target class detection (e.g. `stop sign`, `traffic light`, `roundabout sign`, `parking sign`, `car`).
* **Visual Prompting**: One-shot template matching against reference bounding boxes defined in `config.yaml` across single (`refer_image`) or multiple (`refer_images`) reference files.
* **Spatial Tagging (`trigger_mapper.py`)**: Converts detection bounding boxes into human-readable spatial text tags:
  * Horizontal: `left` ($x < 0.33$), `center` ($0.33 \le x \le 0.66$), `right` ($x > 0.66$).
  * Depth: `close` ($y_{bottom} \ge 0.3$), `far` ($y_{bottom} < 0.3$).
  * Output format: `- roundabout sign (0.92, center-far)`.

### 2.4 Prompt Builder (`src/prompt_builder.py`)
Formats base prompt and second-pass refinement prompts:
* Injects **IMAGE INPUT LAYOUT** section informing VLMs whether multiple separate images or stitched horizontal panels are provided.
* Injects **YOLO OBJECT DETECTOR CONTEXT** section detailing detected objects and spatial tags.
* Injects candidate-specific trigger definitions during 2nd-pass refinement.

### 2.5 LLM Client Layer (`src/llm/`)
Inherits from `BaseLLMClient` (`src/llm/base_llm.py`):
* `GeminiClient`: Google Gemini API integration with rate-limiting retries and image encoding.
* `OllamaClient`: HTTP client connecting to local Ollama server (`http://localhost:11434/api/generate`) with automatic batch sleeping.
* `LlamaCppClient`: Direct Python binding (`llama-cpp-python`) loading `.gguf` models and `.gguf` vision projectors (`mmproj`).
* `GroqClient`: OpenAI-compatible Groq cloud endpoint.
* `OpenCodeZenClient`: OpenAI-compatible OpenCode Zen API endpoint.

### 2.6 Schema Validation (`src/schema.py`)
Enforces output structure using Pydantic:
```python
class ADASPrediction(BaseModel):
    recommended_state: str | None = Field(...)
    reasoning: Optional[str] = None
    step1_scan: Optional[Union[str, List[str]]] = None
    step2_check: Optional[Union[str, List[str]]] = None
    detected_elements: Optional[List[DetectedElement]] = []
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
```
If Pydantic parsing fails due to non-JSON formatting, `SemanticDrivingPredictor` uses regex extraction (`recommended_state: STATE`) to recover valid predictions before classifying as `ERROR`.

### 2.7 Data Loader & Evaluation Package (`src/core/data_loader.py` & `src/core/evaluation/`)
* `DataLoader`: Ingests dataset frames from `data/vlm_evaluation_set/` using `ground_truth_labels.csv`.
* `Evaluator` (`src/core/evaluation/`): Computes per-class precision, recall, F1-score, overall accuracy, valid accuracy, error rate, and average latency (saved to `metrics.txt`). When `include_confidence` is true, calculates confidence calibration (ECE, MCE, Brier score), error association (Point-Biserial correlation, confidence gap), and confident hallucination rates ($\ge 0.80$ and $\ge 0.90$), saved into an isolated `confidence_metrics.txt` file. Generates seaborn confusion matrix heatmaps (`confusion_matrix.png`, and pass1/pass2 heatmaps if 2-pass active) and calibration reliability/distribution diagrams (`calibration_curve.png`, and pass1 curve if 2-pass active).



---

## 3. Setup & Environment Installation

### 3.1 Python Environment & Dependencies
```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install base requirements
pip install -r requirements.txt
```

### 3.2 Local GGUF & CUDA Support
To enable local GGUF inference via `llama_cpp`:
```bash
# Install llama-cpp-python with CUDA support (example for CUDA 12.1)
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121

# Install Hugging Face Hub CLI
pip install -U "huggingface_hub[cli]"

# Download Qwen GGUF weights & vision projector into weights/
mkdir -p weights
hf download unsloth/Qwen3.5-4B-GGUF --include "*Q4_K_M.gguf*" --local-dir ./weights/
hf download unsloth/Qwen3.5-4B-GGUF --include "*mmproj*.gguf" --local-dir ./weights/
```

### 3.3 Environment Variables (`.env`)
Create a `.env` file in the project root:
```env
GEMINI_API_KEY="your_gemini_api_key_here"
GROQ_API_KEY="your_groq_api_key_here"
OPENCODE_ZEN_API_KEY="your_opencode_zen_key_here"
```

---

## 4. Execution Workflows & Command Reference

### 4.1 Batch Evaluation (`main.py`)
Executes evaluation over the configured dataset (`data/vlm_evaluation_set/`), calculating metrics and generating confusion matrices.

```bash
# 1. Standard batch evaluation
python main.py

# 2. Resume an interrupted run directory
python main.py --resume runs/run_20260803_1950

# 3. Start evaluation from a specific frame name
python main.py --start-frame 20250624_080902_454_color.jpg

# 4. Combine resume and start-frame
python main.py --resume runs/run_20260803_1950 --start-frame 20250624_080902_454_color.jpg
```

Outputs are saved to `runs/run_YYYYMMDD_HHMM/` containing `predictions.json`, `metrics.txt`, and `confusion_matrix.png`.

---

### 4.2 Automated Parameter Sweeps & Grid Searches (`scripts/parameter_sweep.py`)

#### Mode 1: YAML Grid Search & Queue (Recommended)
Define experiments in `experiments.yaml`:
```yaml
grid:
  yolo.enabled: [true, false]
  preprocessing.include_cropped: [true, false]
```
Run in the background using `nohup`:
```bash
nohup python scripts/parameter_sweep.py -e experiments.yaml > sweep.log 2>&1 &
```
Monitor progress via `tail -f sweep.log`. When complete, a summary table is displayed and written to `runs/sweep_summary.txt`.

#### Mode 2: Positional CLI Queue
Run specific parameter overrides sequentially:
```bash
python scripts/parameter_sweep.py "system.active_llm=gemini" "system.active_llm=ollama" "llm.ollama.model_name=gemma4:e4b"
```

#### Mode 3: CLI Range Sweep
Vary a single parameter across a list of values:
```bash
python scripts/parameter_sweep.py --param yolo.confidence_threshold --values "0.3, 0.5, 0.7"
```

*Note: `parameter_sweep.py` automatically backs up `config.yaml` to `config.yaml.backup` and restores it upon completion or interrupt.*

---

### 4.3 Querying & Searching Experiment Runs (`scripts/search_runs.py`)

Search, filter, and inspect past experiment runs stored in `runs/`.

```bash
# 1. Search runs by model name
python scripts/search_runs.py "model: gemma4:e4b"

# 2. Filter by accuracy and active YOLO detector
python scripts/search_runs.py "acc > 0.50 yolo: true"

# 3. Filter by provider and weighted F1-score
python scripts/search_runs.py "llm: ollama f1 >= 0.45"

# 4. Detailed inspection of a specific run ID
python scripts/search_runs.py -d run_20260721_2125

# 5. Export search results as a GitHub Markdown table
python scripts/search_runs.py "acc > 0.45" --md

# 6. Output matching runs as JSON
python scripts/search_runs.py "yolo: true" --json
```

---

### 4.4 Comparing 1-Pass vs. 2-Pass Refinement (`scripts/compare_passes.py`)

Analyze the transition dynamics between initial Pass 1 VLM predictions and Pass 2 refined predictions.

```bash
# 1. Analyze 1-pass vs 2-pass inside a single 2-pass run directory
python scripts/compare_passes.py --run runs/run_20260803_1900

# 2. Compare two separate run directories (e.g. 1-pass run vs 2-pass run)
python scripts/compare_passes.py --run1 runs/run_20260803_1652 --run2 runs/run_20260803_1735

# 3. Format comparative output as a Markdown table
python scripts/compare_passes.py --run runs/run_20260803_1900 --md
```

---

### 4.5 Visual Inspection & Client Testing (`scripts/test_llm_clients.py`)

Inspect preprocessed images sent to the LLM and test client responses on sample frames.

```bash
# 1. Test top 3 frames on Groq and OpenCode Zen with OpenCV pop-up window
python scripts/test_llm_clients.py -n 3 -l groq opencode_zen

# 2. Test without OpenCV pop-up window (headless execution)
python scripts/test_llm_clients.py -n 5 -l gemini --no-show-images

# 3. Save preprocessed input previews to a custom directory
python scripts/test_llm_clients.py -n 2 -l active --save-dir logs/my_previews
```

---

### 4.6 Rerunning Metric Calculation (`src/evaluator.py`)
To recalculate metrics and regenerate confusion matrix heatmaps for an existing run directory:
```bash
python src/evaluator.py --run_dir runs/run_20260721_2125
```

---


