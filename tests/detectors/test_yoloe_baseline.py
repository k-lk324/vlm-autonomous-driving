import pytest
from src.detectors.yoloe_baseline import YoloDecisionTree

def test_yolo_decision_tree_rules():
    dt = YoloDecisionTree(confidence_threshold=0.3)
    
    # 1. Roundabout test
    dets_roundabout = [{"class_name": "roundabout sign", "confidence": 0.8, "bbox_xyxy": [10, 10, 50, 50]}]
    state, lat = dt.predict(dets_roundabout)
    assert state == "ROUNDABOUT"
    assert lat >= 0.0

    # 2. Parking test
    dets_parking = [{"class_name": "parking sign", "confidence": 0.5, "bbox_xyxy": [10, 10, 50, 50]}]
    state, lat = dt.predict(dets_parking)
    assert state == "PARKING"

    # 3. Intersection test
    dets_intersection = [{"class_name": "stop sign", "confidence": 0.9, "bbox_xyxy": [10, 10, 50, 50]}]
    state, lat = dt.predict(dets_intersection)
    assert state == "INTERSECTION"

    # 4. None test (car only)
    dets_none = [{"class_name": "car", "confidence": 0.9, "bbox_xyxy": [10, 10, 50, 50]}]
    state, lat = dt.predict(dets_none)
    assert state == "NONE"

    # 5. Low confidence filter test
    dets_low_conf = [{"class_name": "stop sign", "confidence": 0.1, "bbox_xyxy": [10, 10, 50, 50]}]
    state, lat = dt.predict(dets_low_conf)
    assert state == "NONE"
