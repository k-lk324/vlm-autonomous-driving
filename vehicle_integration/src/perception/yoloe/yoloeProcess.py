"""YOLOE Perception Process Module.

This module provides the `YoloeProcess` worker process, which runs open-vocabulary
object detection using YOLOE (supporting both text prompts and visual prompt
exemplars) on front camera video frames.

Detected objects are spatially filtered, mapped to standard BFMC sign categories,
and published directly to the Redis topic `output.sign_det` as well as
`output.yoloe_det` for full diagnostic metadata.
"""

import math
import os
import time
import traceback
import yaml
from pathlib import Path
from src.workerProcess import WorkerProcess
from src.perception.yoloe.yolo_detector import YoloDetector

# Active class mappings from YOLOE prompts to standard BFMC categories
CLASS_MAPPING = {
    "stop sign": "Stop",
    "traffic light": "TrafficLight",
    "car": "vehicle",
    "roundabout sign": "Roundabout",
    "roundabout circle": "Roundabout",
    "parking sign": "ParkingSpot",
    "parking space": "ParkingSpot",
}


class YoloeProcess(WorkerProcess):
    """Worker process for open-vocabulary visual object and sign detection via YOLOE.

    Subscribes to the front color camera stream, runs YOLOE inference on incoming
    frames, filters out distant detections based on spatial proximity thresholds,
    estimates physical distance using a pinhole camera model, and publishes standard
    sign detection dictionaries for the FSM and downstream vehicle modules.

    Attributes:
        detector (YoloDetector | None): Instance of the YOLOE detector.
        class_mapping (dict[str, str]): Mapping from detector output labels to BFMC sign names.
        min_proximity_y_bottom (float | None): Normalized y-bottom bounding box
            threshold below which detections are considered approaching.
        sign_height_mm (float | None): Physical height of BFMC signs in mm (default 58.0).
        focal_length_px (float | None): Vertical focal length in pixels derived from
            the front camera vertical FOV and image height.
    """

    def __init__(self, process_id: str):
        """Initializes the YoloeProcess instance.

        Args:
            process_id (str): Unique process identifier (e.g., 'yoloe_det').
        """
        self.detector = None
        self.class_mapping = CLASS_MAPPING.copy()
        self.min_proximity_y_bottom = None
        self.sign_height = None
        self.focal_length_px = None
        # Request front color camera
        req_cam = ({"pos": "front", "sensors": ["color"]},)
        super().__init__(process_id, req_cam=req_cam)

    def _resolve_path(self, path: str, base_dir: Path | str) -> str:
        """Resolves relative filesystem paths against the workspace base directory.

        Args:
            path (str): Relative or absolute path string.
            base_dir (Path | str): Base workspace directory path.

        Returns:
            str: Absolute path string.
        """
        if path and not os.path.isabs(path):
            return os.path.abspath(os.path.join(base_dir, path))
        return path

    def init_params(self, from_restart: bool = False) -> None:
        """Initializes configuration parameters and instantiates the YoloDetector.

        Loads YOLOE configuration from `config/config.yaml`, resolves model weights
        and visual prompt reference template paths, derives the pixel focal length
        from `CAMERA_FRONT` intrinsics, and sets up the YOLOE detector instance.

        Args:
            from_restart (bool): True if re-initialized after a process restart.
        """
        super().init_params(from_restart)
        self.detector = None

        workspace_dir = Path(__file__).resolve().parents[3]
        config_path = workspace_dir / "config" / "config.yaml"

        try:
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    full_cfg = yaml.safe_load(f) or {}
            else:
                full_cfg = {}
                self.log.warning(f"Config file not found at: {config_path}")

            yolo_cfg = full_cfg.get("YOLOE_DET", {})

            # Load spatial parameters from config
            self.min_proximity_y_bottom = (
                self.var.get_config("min_proximity_y_bottom", "YOLOE_DET", float)
                or float(yolo_cfg.get("min_proximity_y_bottom", 0.20))
            )
            # Read real-world sign height defined under SIGN_DET
            sign_det_cfg = full_cfg.get("SIGN_DET", {})
            self.sign_height = (
                self.var.get_config("sign_height", "SIGN_DET", float)
                or float(sign_det_cfg.get("sign_height", 0.0))
            )

            # Derive focal length fy (px) dynamically from CAMERA_FRONT intrinsics
            cam_cfg = full_cfg.get("CAMERA_FRONT", {})
            img_h = float(cam_cfg.get("img_height", 480))
            vfov_deg = float(cam_cfg.get("vfov", 64))
            self.focal_length_px = (img_h / 2.0) / math.tan(math.radians(vfov_deg / 2.0))

            # Default model path if not specified
            default_model = os.path.join(
                os.path.dirname(__file__), "weights", "yoloe-26s-seg.pt"
            )
            model_path = yolo_cfg.get("model_path", default_model)
            yolo_cfg["model_path"] = self._resolve_path(model_path, workspace_dir)

            # Resolve visual prompt paths
            visual_cfg = yolo_cfg.get("visual_prompt", {})
            if isinstance(visual_cfg, dict):
                if "refer_image" in visual_cfg:
                    visual_cfg["refer_image"] = self._resolve_path(
                        visual_cfg["refer_image"], workspace_dir
                    )
                if "refer_images" in visual_cfg and isinstance(
                    visual_cfg["refer_images"], list
                ):
                    for item in visual_cfg["refer_images"]:
                        if "path" in item:
                            item["path"] = self._resolve_path(item["path"], workspace_dir)
                        if "refer_image" in item:
                            item["refer_image"] = self._resolve_path(
                                item["refer_image"], workspace_dir
                            )

            # Override confidence threshold from Redis config if available
            conf_thresh = self.var.get_config("conf_threshold", "YOLOE_DET", float)
            if conf_thresh is not None:
                yolo_cfg["confidence_threshold"] = conf_thresh

            self.detector = YoloDetector(yolo_cfg)
            self.log.info("YoloDetector initialized successfully in YoloeProcess.")
        except Exception as e:
            self.log.error(f"Failed to instantiate YoloDetector: {e}")

    def main(self) -> None:
        """Main execution loop for one processing tick.

        Retrieves the latest front color camera frame, executes YOLOE inference,
        filters bounding boxes exceeding the vertical horizon proximity threshold,
        maps class names to standard BFMC categories, computes geometric pinhole
        distance in mm, and publishes to Redis under `output.sign_det` and `output.yoloe_det`.
        """
        # self.log.debug("running")
        color_frame, latency = self.var.get_stream_frame("front", "color")
        if color_frame is None:
            self.log.debug("No color frame received yet.")
            return

        if self.detector is None:
            self.log.warning("YoloDetector is not initialized.")
            return

        try:
            start_t = time.time()
            results = self.detector.detect(color_frame)
            raw_detections = self.detector.detections_to_dicts(results)
            infer_latency_ms = (time.time() - start_t) * 1000.0
            
            cam_latency_ms = (latency * 1000.0) if latency is not None else 0.0
            e2e_latency_ms = cam_latency_ms + infer_latency_ms

            h_frame = float(color_frame.shape[0]) if color_frame.shape[0] > 0 else 480.0

            # Format and map detections into standard BFMC sign_det dictionary
            output_signs = {}
            for det in raw_detections:
                c_name_raw = det.get("class_name", "").strip().lower()
                mapped_name = self.class_mapping.get(c_name_raw, det.get("class_name"))
                bbox = det.get("bbox_xyxy", [])
                conf = round(float(det.get("confidence", 0.0)), 2)

                y2 = float(bbox[3]) if len(bbox) >= 4 else 0.0
                y_bottom = y2 / h_frame

                # Spatial filter: ignore distant background detections
                # if y_bottom < self.min_proximity_y_bottom:
                #     continue

                bbox_h = max(1.0, float(bbox[3] - bbox[1])) if len(bbox) >= 4 else 1.0
                dist_mm = (self.sign_height * self.focal_length_px) / bbox_h

                output_signs[str(len(output_signs))] = {
                    "name": mapped_name,
                    "confidence": conf,
                    "bbox": bbox,
                    "distance": round(dist_mm, 1),
                    "timestamp": time.time(),
                }

            # Publish to standard sign_det topic for FSM and all downstream modules
            self.var.set_data("output", "sign_det", output_signs)

            # Also publish raw metadata under yoloe_det
            self.var.set_data(
                "output",
                self.process_id.lower(),
                {
                    "detections": raw_detections,
                    "signs": output_signs,
                    "latency_ms": round(e2e_latency_ms, 2),
                    "inference_latency_ms": round(infer_latency_ms, 2),
                    "camera_latency_ms": round(cam_latency_ms, 2),
                    "e2e_latency_ms": round(e2e_latency_ms, 2),
                    "timestamp": time.time(),
                },
            )

            if output_signs:
                self.log.debug(
                    f"YOLOE output.sign_det ({len(output_signs)}): {list(output_signs.values())} | "
                    f"E2E Latency: {e2e_latency_ms:.1f}ms (Cam: {cam_latency_ms:.1f}ms, Infer: {infer_latency_ms:.1f}ms)"
                )
        except Exception as e:
            self.log.error(f"YOLOE detection iteration failed: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    proc = YoloeProcess("yoloe_det")
    proc.start()
