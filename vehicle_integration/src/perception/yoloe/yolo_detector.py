"""YOLOE Open-Vocabulary Object Detector Module.

Supports:
1. Pure TensorRT (.engine) execution without PyTorch / Ultralytics dependencies.
2. Ultralytics YOLOE (.pt) execution for text prompts and visual prompt embeddings.
"""

import os
import cv2
import numpy as np


class TrtEngineDetector:
    """Pure TensorRT engine runner for YOLOE without PyTorch or Ultralytics runtime dependencies."""

    def __init__(self, config: dict):
        self.engine_path = config["model_path"]
        self.conf_threshold = config.get("confidence_threshold", 0.3)
        self.nms_threshold = config.get("nms_threshold", 0.45)
        text_cfg = config.get("text_prompt", {})
        self.target_classes = text_cfg.get("target_classes") or config.get(
            "target_classes",
            ["stop sign", "traffic light", "car", "roundabout sign", "parking sign"],
        )

        import pycuda.driver as cuda
        import tensorrt as trt

        self.cuda = cuda
        self.trt = trt

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(self.engine_path, "rb") as f, trt.Runtime(self.trt_logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.host_inputs = []
        self.cuda_inputs = []
        self.host_outputs = []
        self.cuda_outputs = []
        self.bindings = []
        self.input_shape = (1, 3, 384, 640)
        self.output_shape = None

        num_tensors = (
            self.engine.num_io_tensors
            if hasattr(self.engine, "num_io_tensors")
            else len(self.engine)
        )
        for i in range(num_tensors):
            name = (
                self.engine.get_tensor_name(i)
                if hasattr(self.engine, "get_tensor_name")
                else self.engine[i]
            )
            shape = (
                tuple(self.engine.get_tensor_shape(name))
                if hasattr(self.engine, "get_tensor_shape")
                else tuple(self.engine.get_binding_shape(i))
            )
            dtype = trt.nptype(
                self.engine.get_tensor_dtype(name)
                if hasattr(self.engine, "get_tensor_dtype")
                else self.engine.get_binding_dtype(i)
            )

            resolved_shape = tuple(1 if dim == -1 else dim for dim in shape)
            size = trt.volume(resolved_shape)
            host_mem = cuda.pagelocked_empty(size, dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(cuda_mem))

            is_input = (
                self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                if hasattr(self.engine, "get_tensor_mode")
                else self.engine.binding_is_input(i)
            )
            if is_input:
                self.input_shape = resolved_shape
                self.host_inputs.append(host_mem)
                self.cuda_inputs.append(cuda_mem)
            else:
                if self.output_shape is None:
                    self.output_shape = resolved_shape
                self.host_outputs.append(host_mem)
                self.cuda_outputs.append(cuda_mem)

    def detect(self, frame: np.ndarray, custom_classes: list[str] | None = None) -> dict:
        orig_h, orig_w = frame.shape[:2]
        _, _, in_h, in_w = self.input_shape

        img_resized = cv2.resize(frame, (in_w, in_h))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
        np.copyto(self.host_inputs[0], img_norm.ravel())

        self.cuda.memcpy_htod_async(self.cuda_inputs[0], self.host_inputs[0], self.stream)

        if hasattr(self.context, "execute_async_v3"):
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                self.context.set_tensor_address(name, self.bindings[i])
            self.context.execute_async_v3(self.stream.handle)
        else:
            self.context.execute_async_v2(
                bindings=self.bindings, stream_handle=self.stream.handle
            )

        for host_out, cuda_out in zip(self.host_outputs, self.cuda_outputs):
            self.cuda.memcpy_dtoh_async(host_out, cuda_out, self.stream)
        self.stream.synchronize()
        # Parse detections
        out = self.host_outputs[0].reshape(self.output_shape)
        if out.ndim == 3:
            if out.shape[1] < out.shape[2]:
                out = np.transpose(out, (0, 2, 1))
            preds = out[0]
        elif out.ndim > 3:
            preds = out.reshape(-1, out.shape[-1])
        else:
            preds = out

        boxes, scores, class_ids = [], [], []
        classes = custom_classes or self.target_classes
        scale_x = float(orig_w) / float(in_w)
        scale_y = float(orig_h) / float(in_h)

        for pred in preds:
            pred = np.asarray(pred).flatten()
            if len(pred) >= 5:
                cls_scores = (
                    pred[4 : 4 + len(classes)] if len(pred) > 4 + len(classes) else pred[4:]
                )
                if len(cls_scores) == 0:
                    continue
                score = float(np.max(cls_scores))
                if score < self.conf_threshold:
                    continue
                cls_id = int(np.argmax(cls_scores))
                cx = float(pred[0])
                cy = float(pred[1])
                w = float(pred[2])
                h = float(pred[3])

                x1 = int(max(0.0, (cx - w / 2.0) * scale_x))
                y1 = int(max(0.0, (cy - h / 2.0) * scale_y))
                w_box = int(min(float(orig_w - x1), w * scale_x))
                h_box = int(min(float(orig_h - y1), h * scale_y))

                boxes.append([x1, y1, w_box, h_box])
                scores.append(score)
                class_ids.append(cls_id)

        nms_indices = cv2.dnn.NMSBoxes(
            boxes, scores, self.conf_threshold, self.nms_threshold
        )
        detections = []
        if len(nms_indices) > 0:
            for idx in np.array(nms_indices).flatten():
                c_id = class_ids[idx]
                c_name = classes[c_id] if c_id < len(classes) else f"class_{c_id}"
                bx, by, bw, bh = boxes[idx]
                detections.append(
                    {
                        "class_name": c_name,
                        "confidence": float(scores[idx]),
                        "bbox_xyxy": [float(bx), float(by), float(bx + bw), float(by + bh)],
                    }
                )

        return {"pure_trt_detections": detections}


class YoloDetector:
    """Open-vocabulary object detector supporting both pure TensorRT (.engine) and PyTorch (.pt)."""

    def __init__(self, config: dict):
        self.is_engine = str(config.get("model_path", "")).endswith((".engine", ".onnx"))

        if self.is_engine:
            self.trt_detector = TrtEngineDetector(config)
            self.model = None
            return

        import torch
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        self.torch = torch
        self.YOLOEVPSegPredictor = YOLOEVPSegPredictor
        self.model = YOLOE(config["model_path"])
        self.global_threshold = config.get("confidence_threshold", 0.3)

        # Parse Text Prompt settings (with backward compatibility)
        text_cfg = config.get("text_prompt", {})
        if isinstance(text_cfg, dict):
            self.text_enabled = text_cfg.get("enabled", True)
            self.text_classes = text_cfg.get(
                "target_classes", config.get("target_classes", None)
            )
            self.text_threshold = text_cfg.get(
                "confidence_threshold", self.global_threshold
            )
        else:
            self.text_enabled = True
            self.text_classes = config.get("target_classes", None)
            self.text_threshold = self.global_threshold

        # Parse Visual Prompt settings
        visual_cfg = config.get("visual_prompt", {})
        if isinstance(visual_cfg, dict):
            self.visual_enabled = visual_cfg.get(
                "enabled",
                "refer_image" in visual_cfg or "refer_images" in visual_cfg,
            )
            self.visual_threshold = visual_cfg.get(
                "confidence_threshold", self.global_threshold
            )

            # Support both single refer_image and multi refer_images
            ref_images_list = []
            if "refer_images" in visual_cfg and isinstance(
                visual_cfg["refer_images"], list
            ):
                ref_images_list.extend(visual_cfg["refer_images"])

            if "refer_image" in visual_cfg and visual_cfg["refer_image"]:
                if not any(
                    (
                        item.get("path") == visual_cfg["refer_image"]
                        or item.get("refer_image") == visual_cfg["refer_image"]
                    )
                    for item in ref_images_list
                ):
                    ref_images_list.append(
                        {
                            "path": visual_cfg["refer_image"],
                            "objects": visual_cfg.get("objects", []),
                        }
                    )

            self.visual_targets = []
            for item in ref_images_list:
                img_path = item.get("path") or item.get("refer_image")
                objs = item.get("objects", [])

                # Ignore objects with placeholder bboxes like [0, 0, 0, 0] or non-positive coordinates
                valid_objs = [
                    o
                    for o in objs
                    if o.get("bbox") and any(x > 0 for x in o["bbox"])
                ]
                if not img_path or not valid_objs:
                    continue

                bboxes = []
                clses = []
                class_names = []
                name_to_cls = {}
                for obj in valid_objs:
                    name = obj["name"]
                    if name not in name_to_cls:
                        name_to_cls[name] = len(name_to_cls)
                        class_names.append(name)
                    cls_id = name_to_cls[name]
                    bboxes.append(obj["bbox"])
                    clses.append(cls_id)

                prompts = {
                    "bboxes": np.array(bboxes),
                    "cls": np.array(clses),
                }
                self.visual_targets.append(
                    {
                        "refer_image": img_path,
                        "visual_prompts": prompts,
                        "class_names": class_names,
                    }
                )

            # Cache Visual Prompt Embeddings (VPE) once during initialization
            self.cached_vpe = None
            self.visual_class_names_flat = []
            if self.visual_targets:
                try:
                    from ultralytics.cfg import get_cfg

                    args = get_cfg()
                    device = 0 if self.torch.cuda.is_available() else "cpu"
                    predictor = YOLOEVPSegPredictor(
                        overrides={
                            "task": getattr(self.model.model, "task", "segment"),
                            "mode": "predict",
                            "save": False,
                            "verbose": False,
                            "batch": 1,
                            "device": device,
                            "quantize": args.quantize,
                            "imgsz": args.imgsz,
                        }
                    )
                    predictor.setup_model(model=self.model.model, verbose=False)
                    vpe_list = []
                    for target in self.visual_targets:
                        predictor.set_prompts(target["visual_prompts"])
                        vpe = predictor.get_vpe(target["refer_image"])
                        vpe_list.append(vpe)
                        self.visual_class_names_flat.extend(target["class_names"])
                    if vpe_list:
                        self.cached_vpe = torch.cat(vpe_list, dim=1)
                except Exception as e:
                    self.cached_vpe = None
        else:
            self.visual_enabled = False
            self.visual_threshold = self.global_threshold
            self.visual_targets = []
            self.cached_vpe = None
            self.visual_class_names_flat = []

        # Combine text and visual prompt embeddings once at initialization
        self.unified_class_names = []
        embeddings_list = []
        device = "cuda:0" if self.torch.cuda.is_available() else "cpu"

        if self.text_enabled and self.text_classes:
            try:
                text_pe = self.model.get_text_pe(self.text_classes)
                if text_pe is not None:
                    embeddings_list.append(text_pe.to(device))
                    self.unified_class_names.extend(self.text_classes)
            except Exception:
                pass

        if self.visual_enabled and self.cached_vpe is not None:
            embeddings_list.append(self.cached_vpe.to(device))
            self.unified_class_names.extend(self.visual_class_names_flat)

        if embeddings_list and self.unified_class_names:
            try:
                combined_pe = torch.cat(embeddings_list, dim=1)
                self.model.set_classes(self.unified_class_names, combined_pe)
            except Exception:
                pass

    def detect(self, frame: np.ndarray, custom_classes: list[str] | None = None) -> dict:
        """Runs object detection in a single ultra-fast GPU forward pass."""
        if self.is_engine:
            return self.trt_detector.detect(frame, custom_classes)

        predict_kwargs = {"conf": self.global_threshold, "verbose": False}
        if self.torch.cuda.is_available():
            predict_kwargs["device"] = 0

        res = self.model.predict(frame, **predict_kwargs)
        return {"unified": res}

    def format_to_text(self, results: dict) -> str:
        """Converts raw detection results into a comma-separated summary string."""
        if "pure_trt_detections" in results:
            return ", ".join(
                f"{d['class_name']} (conf: {d['confidence']:.2f})"
                for d in results["pure_trt_detections"]
            )

        detections = []
        if "unified" in results:
            for r in results["unified"]:
                for box in r.boxes:
                    detections.append(
                        f"{r.names[int(box.cls)]} (conf: {float(box.conf):.2f})"
                    )

        return ", ".join(detections) if detections else ""

    def detections_to_dicts(self, results: dict) -> list[dict]:
        """Extracts structured detection dictionaries from detection results."""
        if "pure_trt_detections" in results:
            return results["pure_trt_detections"]

        detections = []
        if "unified" in results:
            for r in results["unified"]:
                for box in r.boxes:
                    cls_id = int(box.cls)
                    name = r.names.get(cls_id, f"cls_{cls_id}") if isinstance(r.names, dict) else r.names[cls_id]
                    detections.append(
                        {
                            "class_name": name,
                            "confidence": float(box.conf),
                            "bbox_xyxy": box.xyxy[0].tolist(),
                        }
                    )

        return detections

