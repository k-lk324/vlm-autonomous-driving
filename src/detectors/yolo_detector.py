import torch
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
from ultralytics import YOLOE
import numpy as np

class YoloDetector:
    def __init__(self, config):
        # Load the YOLOE model (open-vocabulary)
        self.model = YOLOE(config['model_path'])
        self.global_threshold = config.get('confidence_threshold', 0.3)
        
        # Parse Text Prompt settings (with backward compatibility)
        text_cfg = config.get('text_prompt', {})
        if isinstance(text_cfg, dict):
            self.text_enabled = text_cfg.get('enabled', True)
            self.text_classes = text_cfg.get('target_classes', config.get('target_classes', None))
            self.text_threshold = text_cfg.get('confidence_threshold', self.global_threshold)
        else:
            self.text_enabled = True
            self.text_classes = config.get('target_classes', None)
            self.text_threshold = self.global_threshold
            
        # Parse Visual Prompt settings
        visual_cfg = config.get('visual_prompt', {})
        if isinstance(visual_cfg, dict):
            self.visual_enabled = visual_cfg.get('enabled', 'refer_image' in visual_cfg or 'refer_images' in visual_cfg)
            self.visual_threshold = visual_cfg.get('confidence_threshold', self.global_threshold)
            
            # Support both single refer_image and multi refer_images
            ref_images_list = []
            if 'refer_images' in visual_cfg and isinstance(visual_cfg['refer_images'], list):
                ref_images_list.extend(visual_cfg['refer_images'])
            
            if 'refer_image' in visual_cfg and visual_cfg['refer_image']:
                # Avoid duplicate if refer_image is also in refer_images
                if not any((item.get('path') == visual_cfg['refer_image'] or item.get('refer_image') == visual_cfg['refer_image']) for item in ref_images_list):
                    ref_images_list.append({
                        "path": visual_cfg['refer_image'],
                        "objects": visual_cfg.get('objects', [])
                    })

            self.visual_targets = []
            for item in ref_images_list:
                img_path = item.get('path') or item.get('refer_image')
                objs = item.get('objects', [])
                
                # Ignore objects with placeholder bboxes like [0, 0, 0, 0] or non-positive coordinates
                valid_objs = [o for o in objs if o.get('bbox') and any(x > 0 for x in o['bbox'])]
                if not img_path or not valid_objs:
                    continue

                bboxes = []
                clses = []
                class_names = []
                name_to_cls = {}
                for obj in valid_objs:
                    name = obj['name']
                    if name not in name_to_cls:
                        name_to_cls[name] = len(name_to_cls)
                        class_names.append(name)
                    cls_id = name_to_cls[name]
                    bboxes.append(obj['bbox'])
                    clses.append(cls_id)

                prompts = {
                    "bboxes": np.array(bboxes),
                    "cls": np.array(clses)
                }
                self.visual_targets.append({
                    "refer_image": img_path,
                    "visual_prompts": prompts,
                    "class_names": class_names
                })

            # Cache Visual Prompt Embeddings (VPE) once during initialization
            self.cached_vpe = None
            self.visual_class_names_flat = []
            self.visual_prompt_names = []
            if self.visual_targets:
                try:
                    from ultralytics.cfg import get_cfg
                    args = get_cfg()
                    predictor = YOLOEVPSegPredictor(overrides={
                        'task': getattr(self.model.model, 'task', 'segment'),
                        'mode': 'predict',
                        'save': False,
                        'verbose': False,
                        'batch': 1,
                        'device': args.device,
                        'quantize': args.quantize,
                        'imgsz': args.imgsz
                    })
                    predictor.setup_model(model=self.model.model, verbose=False)
                    vpe_list = []
                    for target in self.visual_targets:
                        predictor.set_prompts(target["visual_prompts"])
                        vpe = predictor.get_vpe(target["refer_image"])
                        vpe_list.append(vpe)
                        self.visual_class_names_flat.extend(target["class_names"])
                    if vpe_list:
                        self.cached_vpe = torch.cat(vpe_list, dim=1)
                        self.visual_prompt_names = [f"obj_{i}" for i in range(len(self.visual_class_names_flat))]
                except Exception:
                    self.cached_vpe = None
        else:
            self.visual_enabled = False
            self.visual_threshold = self.global_threshold
            self.visual_targets = []
            self.cached_vpe = None
            self.visual_class_names_flat = []
            self.visual_prompt_names = []

        if not self.visual_enabled or not self.visual_targets:
            # Fallback initialization for text classes if visual prompt is disabled/empty
            if self.text_enabled and self.text_classes:
                self.model.set_classes(self.text_classes)

    @property
    def refer_image(self):
        return self.visual_targets[0]["refer_image"] if self.visual_targets else None

    @property
    def visual_prompts(self):
        return self.visual_targets[0]["visual_prompts"] if self.visual_targets else {"bboxes": np.empty((0, 4)), "cls": np.empty((0,))}

    @property
    def visual_class_names(self):
        return self.visual_targets[0]["class_names"] if self.visual_targets else []

    def detect(self, frame, custom_classes=None):
        """
        Runs YOLOE object detection (text prompt and/or visual prompt) on the frame.
        Returns a dictionary of result objects keyed by 'text' and/or 'visual'.
        """
        results = {}
        
        # Text prompt detection
        if self.text_enabled:
            classes = custom_classes if custom_classes is not None else self.text_classes
            if classes:
                self.model.set_classes(classes)
            results["text"] = self.model.predict(frame, conf=self.text_threshold)
            
        # Visual prompt detection
        if self.visual_enabled and self.visual_targets:
            if self.cached_vpe is not None:
                self.model.set_classes(self.visual_prompt_names, self.cached_vpe)
                res = self.model.predict(frame, conf=self.visual_threshold)
                results["visual"] = [(res, self.visual_class_names_flat)]
            else:
                visual_results = []
                for target in self.visual_targets:
                    res = self.model.predict(
                        frame,
                        conf=self.visual_threshold,
                        refer_image=target["refer_image"],
                        visual_prompts=target["visual_prompts"],
                        predictor=YOLOEVPSegPredictor
                    )
                    visual_results.append((res, target["class_names"]))
                results["visual"] = visual_results
            
        return results

    def format_to_text(self, results):
        # Convert detection results into a natural language string for the LLM
        detections = []
        if "text" in results:
            for r in results["text"]:
                for box in r.boxes:
                    detections.append(f"{r.names[int(box.cls)]} (conf: {box.conf:.2f})")
                    
        if "visual" in results:
            for res_list, class_names in results["visual"]:
                for r in res_list:
                    for box in r.boxes:
                        cls_id = int(box.cls)
                        class_name = class_names[cls_id] if cls_id < len(class_names) else f"visual_match_{cls_id}"
                        detections.append(f"{class_name} (conf: {box.conf:.2f})")
                    
        return ", ".join(detections) if detections else ""

    def detections_to_dicts(self, results):
        """Extract structured detection dicts with class name, confidence, and bbox."""
        detections = []
        if "text" in results:
            for r in results["text"]:
                for box in r.boxes:
                    detections.append({
                        "class_name": r.names[int(box.cls)],
                        "confidence": float(box.conf),
                        "bbox_xyxy": box.xyxy[0].tolist(),
                    })
                    
        if "visual" in results:
            for res_list, class_names in results["visual"]:
                for r in res_list:
                    for box in r.boxes:
                        cls_id = int(box.cls)
                        class_name = class_names[cls_id] if cls_id < len(class_names) else f"visual_match_{cls_id}"
                        detections.append({
                            "class_name": class_name,
                            "confidence": float(box.conf),
                            "bbox_xyxy": box.xyxy[0].tolist(),
                        })
                    
        return detections