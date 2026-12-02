# Vehicle Integration

This directory contains the vehicle-side implementation developed as part of the diploma thesis and integrated into the autonomous vehicle software of the VROOM student team at Aristotle University of Thessaloniki.

## Components

| Component | Location |
|---|---|
| VLM-based semantic perception and temporal stabilization | `src/perception/semantic_driving/` |
| YOLOE-based object detection | `src/perception/yoloe/` |
| Telemetry collection | `src/publish/` |
| Experimental setup management | `src/utils/pipeline_config.py` |
| Experiment tracking and evaluation | `tools/` |
| Map-based ground truth | `config/ground_truth_map.yaml` |
| FSM integration methodology | [fsm_integration.md](fsm_integration.md) |

## Architecture

The semantic driving process sends camera frames to the remote inference server implemented in `scripts/api_server.py` in the main repository. The returned predictions are temporally stabilized and published through Redis for use by the vehicle's finite state machine (FSM).

The YOLOE process performs onboard object detection and provides detections through the existing perception interfaces.

Both perception processes run on the NVIDIA Jetson, while telemetry is collected on the Raspberry Pi.

## Experimental Setups

Four perception configurations were evaluated on the vehicle:

| Setup | Object detector | VLM |
|---|---|---|
| Baseline | Conventional | NO |
| Config A | YOLOE | NO |
| Config B | Conventional | YES |
| Proposed | YOLOE | YES |

## Integration with VROOM

The original directory structure and imports have been preserved to reflect the implementation used during the vehicle experiments.

The included modules depend on the existing VROOM software infrastructure, including its process management, Redis communication, camera interfaces and driving logic.

As the VROOM repository is private, only selected components developed for the thesis are included here. The modifications to the existing FSM are described separately in [fsm_integration.md](fsm_integration.md).

Consequently, this directory serves as an implementation reference and is not intended to operate as a standalone application.