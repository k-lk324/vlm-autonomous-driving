from typing import Dict, List

# Named constants for spatial layout grid partitioning
LEFT_THIRD_THRESHOLD = 1.0 / 3.0
RIGHT_THIRD_THRESHOLD = 2.0 / 3.0
PROXIMITY_DEPTH_THRESHOLD = 0.3


def _spatial_tag(bbox_xyxy: List[float], frame_width: int, frame_height: int) -> str:
    """
    Derives a high-level spatial tag (e.g. 'left-close', 'center-far') from bounding box coordinates.

    Args:
        bbox_xyxy (List[float]): Bounding box in [x1, y1, x2, y2] pixel format.
        frame_width (int): Frame width in pixels.
        frame_height (int): Frame height in pixels.

    Returns:
        str: Formatted spatial tag.
    """
    if not bbox_xyxy or len(bbox_xyxy) < 4 or frame_width <= 0 or frame_height <= 0:
        return "unknown"

    x_center = (bbox_xyxy[0] + bbox_xyxy[2]) / 2.0 / frame_width
    y_bottom = bbox_xyxy[3] / frame_height

    if x_center < LEFT_THIRD_THRESHOLD:
        horizontal = "left"
    elif x_center > RIGHT_THIRD_THRESHOLD:
        horizontal = "right"
    else:
        horizontal = "center"

    depth = "close" if y_bottom >= PROXIMITY_DEPTH_THRESHOLD else "far"
    return f"{horizontal}-{depth}"


def map_detections_to_triggers(
    detections: List[Dict],
    frame_width: int,
    frame_height: int,
) -> str:
    """
    Formats YOLOE detections into a flat, spatially-tagged list for LLM reasoning.

    Args:
        detections: List of dicts with keys: class_name, confidence, bbox_xyxy.
        frame_width: Frame width in pixels.
        frame_height: Frame height in pixels.

    Returns:
        Formatted string listing detections with confidences and spatial context.
    """
    if not detections:
        return ""

    lines = ["Detections:"]
    for det in detections:
        name = det["class_name"]
        conf = det["confidence"]
        spatial = _spatial_tag(det["bbox_xyxy"], frame_width, frame_height)
        lines.append(f"- {name} ({conf:.2f}, {spatial})")

    return "\n".join(lines)
