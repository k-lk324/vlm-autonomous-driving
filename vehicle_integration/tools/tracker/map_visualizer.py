"""Map visualizer: draws vehicle trajectory and state transitions with side log panel."""

import os
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import yaml

STATE_COLORS: Dict[str, tuple] = {
    "intersection": (255, 160, 0),    # Cyan/Sky Blue in BGR
    "roundabout": (200, 50, 200),     # Magenta
    "parking": (0, 230, 255),         # Bright Yellow
    "lane_keeping": (200, 200, 200),  # Light gray
}
DEFAULT_COLOR = (0, 255, 255)         # Yellow


def draw_state_changes_on_map(
    state_changes: List[Dict[str, Any]],
    setup_id: str,
    scenario: str,
    trial_num: int,
    trajectory: Optional[List[Dict[str, Any]]] = None,
    missed_transitions: Optional[List[Dict[str, Any]]] = None,
    interventions: Optional[List[Dict[str, Any]]] = None,
    config_path: str = "config/config.yaml",
    output_dir: str = "experiments/maps",
) -> Optional[str]:
    """
    Renders vehicle trajectory, state transition points, and intervention events onto
    the track map image with automatic cluster fan-out for multi-loop runs,
    a top metrics header, and an integrated right-side chronological event log.
    """
    valid_transitions = [
        sc for sc in state_changes
        if sc.get("location") and isinstance(sc["location"], dict)
        and "x" in sc["location"] and "y" in sc["location"]
    ]
    valid_traj = [
        pt for pt in (trajectory or [])
        if isinstance(pt, dict) and "x" in pt and "y" in pt
    ]
    valid_interventions = [
        it for it in (interventions or [])
        if it.get("location") and isinstance(it["location"], dict)
        and "x" in it["location"] and "y" in it["location"]
    ]

    # Load map name and MAP_PARAMS from config.yaml
    map_name = "lab_track_2026"
    map_params = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
                path_cfg = cfg.get("PATH", {})
                map_name = path_cfg.get("map", "lab_track_2026")
                map_params = path_cfg.get(map_name.upper(), {}).get("MAP_PARAMS", {})
        except Exception:
            pass

    map_img_path = os.path.join("src/perception/path/maps", f"{map_name}.png")
    if not os.path.exists(map_img_path):
        return None

    map_img = cv2.imread(map_img_path)
    if map_img is None:
        return None

    h_img, w_img = map_img.shape[:2]
    max_x = float(map_params.get("max_x") or 9.0)
    max_y = float(map_params.get("max_y") or 8.4)
    x_shift = float(map_params.get("x_shift") or 0.0)
    y_shift = float(map_params.get("y_shift") or 0.0)

    # Dedicated top bar and side panel dimensions
    top_bar_h = 60
    side_panel_w = 480
    canvas_h = h_img + top_bar_h
    canvas_w = w_img + side_panel_w

    # Create composite canvas
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)  # Dark gray background

    # Copy map image into left area below top bar
    canvas[top_bar_h:top_bar_h + h_img, 0:w_img] = map_img

    def to_pixel(x_m: float, y_m: float) -> tuple[int, int]:
        px = int((x_m - x_shift) * (w_img / max_x))
        py = int((y_m - y_shift) * (h_img / max_y)) + top_bar_h
        return max(0, min(w_img - 1, px)), max(top_bar_h, min(canvas_h - 1, py))

    # 1. Draw vehicle trajectory on map (multi-lap color differentiation)
    if len(valid_traj) > 1:
        n_pts = len(valid_traj)
        if n_pts > 40:
            half_idx = n_pts // 2
            # Lap 1 trajectory (Sky Blue)
            pts_lap1 = np.array([to_pixel(p["x"], p["y"]) for p in valid_traj[:half_idx + 1]], dtype=np.int32)
            cv2.polylines(canvas, [pts_lap1], isClosed=False, color=(240, 180, 50), thickness=2, lineType=cv2.LINE_AA)

            # Lap 2 trajectory (Amber Orange)
            pts_lap2 = np.array([to_pixel(p["x"], p["y"]) for p in valid_traj[half_idx:]], dtype=np.int32)
            cv2.polylines(canvas, [pts_lap2], isClosed=False, color=(40, 140, 245), thickness=2, lineType=cv2.LINE_AA)
        else:
            traj_pts = np.array([to_pixel(p["x"], p["y"]) for p in valid_traj], dtype=np.int32)
            cv2.polylines(canvas, [traj_pts], isClosed=False, color=(240, 180, 50), thickness=2, lineType=cv2.LINE_AA)

        # Mark Start Point
        start_pt = to_pixel(valid_traj[0]["x"], valid_traj[0]["y"])
        cv2.circle(canvas, (int(start_pt[0]), int(start_pt[1])), 7, (0, 220, 0), -1)
        cv2.circle(canvas, (int(start_pt[0]), int(start_pt[1])), 9, (255, 255, 255), 1)
        cv2.putText(canvas, "START", (int(start_pt[0]) + 10, int(start_pt[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1, cv2.LINE_AA)

        # Mark End Point
        end_pt = to_pixel(valid_traj[-1]["x"], valid_traj[-1]["y"])
        cv2.circle(canvas, (int(end_pt[0]), int(end_pt[1])), 7, (0, 0, 230), -1)
        cv2.circle(canvas, (int(end_pt[0]), int(end_pt[1])), 9, (255, 255, 255), 1)
        cv2.putText(canvas, "END", (int(end_pt[0]) + 10, int(end_pt[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1, cv2.LINE_AA)

    elif not valid_traj and len(valid_transitions) > 1:
        prev_pt = None
        for sc in valid_transitions:
            loc = sc["location"]
            curr_pt = to_pixel(loc["x"], loc["y"])
            if prev_pt is not None:
                cv2.arrowedLine(canvas, prev_pt, curr_pt, (120, 120, 120), 2, tipLength=0.03)
            prev_pt = curr_pt

    # 2. Gather all map markers (state transitions & interventions) for de-overlapping
    all_markers: List[Dict[str, Any]] = []
    for idx, sc in enumerate(valid_transitions, start=1):
        all_markers.append({
            "kind": "trans",
            "idx": idx,
            "badge": str(idx),
            "loc": sc["location"],
            "pixel": to_pixel(sc["location"]["x"], sc["location"]["y"]),
            "data": sc,
        })

    for it_idx, it in enumerate(valid_interventions, start=1):
        badge_num = it.get("idx", it_idx)
        all_markers.append({
            "kind": "interv",
            "idx": badge_num,
            "badge": f"I{badge_num}",
            "loc": it["location"],
            "pixel": to_pixel(it["location"]["x"], it["location"]["y"]),
            "data": it,
        })

    # Cluster overlapping markers within 26 pixels
    clusters: List[List[Dict[str, Any]]] = []
    for m in all_markers:
        px, py = m["pixel"]
        placed = False
        for c in clusters:
            cx = sum(item["pixel"][0] for item in c) / len(c)
            cy = sum(item["pixel"][1] for item in c) / len(c)
            if np.hypot(px - cx, py - cy) < 26.0:
                c.append(m)
                placed = True
                break
        if not placed:
            clusters.append([m])

    # Draw markers on map with automatic radial fan-out & leader lines for co-located events
    for c in clusters:
        if len(c) == 1:
            m = c[0]
            _draw_map_badge(canvas, m, m["pixel"])
        else:
            cx = int(sum(item["pixel"][0] for item in c) / len(c))
            cy = int(sum(item["pixel"][1] for item in c) / len(c))
            # True anchor point on track
            cv2.circle(canvas, (cx, cy), 4, (0, 240, 255), -1)
            cv2.circle(canvas, (cx, cy), 6, (0, 0, 0), 1)

            K = len(c)
            radius = 24.0 + (K - 2) * 5.0
            for k, m in enumerate(c):
                if K == 2:
                    angle = -np.pi / 4 if k == 0 else 3 * np.pi / 4
                else:
                    angle = -np.pi / 2 + k * (2 * np.pi / K)

                dx = int(radius * np.cos(angle))
                dy = int(radius * np.sin(angle))
                target_x = max(16, min(w_img - 16, cx + dx))
                target_y = max(top_bar_h + 16, min(canvas_h - 16, cy + dy))
                target_pt = (target_x, target_y)

                # Anti-aliased leader line connecting true location to dispersed badge
                cv2.line(canvas, (cx, cy), target_pt, (180, 180, 180), 1, cv2.LINE_AA)
                _draw_map_badge(canvas, m, target_pt)

    # 3. Top Header Bar
    cv2.rectangle(canvas, (0, 0), (canvas_w, top_bar_h), (20, 20, 20), -1)
    cv2.line(canvas, (0, top_bar_h - 1), (canvas_w, top_bar_h - 1), (240, 180, 50), 2)

    header_title = f"TRIAL #{trial_num} | Setup {setup_id} | Scenario: {scenario}"
    cv2.putText(canvas, header_title, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    succ_cnt = sum(1 for sc in state_changes if sc.get("user_verified_success", True))
    spur_cnt = sum(1 for sc in state_changes if not sc.get("user_verified_success", True))
    miss_cnt = len(missed_transitions or [])
    int_cnt = len(valid_interventions)
    metrics_str = f"Trans: {len(state_changes)} | OK: {succ_cnt} | Spur: {spur_cnt} | Miss: {miss_cnt} | Int: {int_cnt}"
    cv2.putText(canvas, metrics_str, (canvas_w - 470, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 255), 1, cv2.LINE_AA)

    # 4. Right Side Panel: Integrated Chronological Event & Transition Log
    panel_x = w_img
    cv2.line(canvas, (panel_x, top_bar_h), (panel_x, canvas_h), (70, 70, 70), 2)
    cv2.rectangle(canvas, (panel_x + 1, top_bar_h), (canvas_w, canvas_h), (24, 24, 24), -1)

    py_cursor = top_bar_h + 26
    cv2.putText(canvas, "TRIAL EVENT & TRANSITION LOG", (panel_x + 16, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 200, 50), 2, cv2.LINE_AA)
    py_cursor += 10
    cv2.line(canvas, (panel_x + 16, py_cursor), (canvas_w - 16, py_cursor), (60, 60, 60), 1)
    py_cursor += 18

    # Combine state transitions and interventions in chronological order
    combined_log: List[Dict[str, Any]] = []
    for idx, sc in enumerate(state_changes, start=1):
        combined_log.append({
            "kind": "trans",
            "idx": idx,
            "ts": sc.get("timestamp_s", 0.0),
            "data": sc,
        })
    for it_idx, it in enumerate(interventions or [], start=1):
        combined_log.append({
            "kind": "interv",
            "idx": it.get("idx", it_idx),
            "ts": it.get("timestamp_s", 0.0),
            "data": it,
        })
    combined_log.sort(key=lambda item: item["ts"])

    max_log_y = canvas_h - 130  # Reserve space for Missed Events and Legend

    if not combined_log:
        cv2.putText(canvas, "No events recorded.", (panel_x + 16, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 160), 1, cv2.LINE_AA)
        py_cursor += 25
    else:
        for item in combined_log:
            if py_cursor > max_log_y:
                rem_cnt = len(combined_log) - combined_log.index(item)
                cv2.putText(canvas, f"... and {rem_cnt} more events", (panel_x + 16, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 150, 150), 1, cv2.LINE_AA)
                py_cursor += 18
                break

            ts = item["ts"]
            if item["kind"] == "trans":
                sc = item["data"]
                idx = item["idx"]
                to_state = sc.get("to_state", "unknown").lower()
                from_state = sc.get("from_state", "unknown").lower()
                loc = sc.get("location", {})
                loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "N/A"
                is_success = sc.get("user_verified_success", True)
                err_reason = sc.get("error_reason", "")

                color = STATE_COLORS.get(to_state, DEFAULT_COLOR)
                cv2.circle(canvas, (panel_x + 24, py_cursor - 4), 9, color, -1)
                cv2.circle(canvas, (panel_x + 24, py_cursor - 4), 9, (255, 255, 255), 1)
                (bw, bh), _ = cv2.getTextSize(str(idx), cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                cv2.putText(canvas, str(idx), (panel_x + 24 - bw // 2, py_cursor - 4 + bh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)

                trans_text = f"#{idx}: {from_state} -> {to_state}"
                cv2.putText(canvas, trans_text, (panel_x + 38, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                py_cursor += 16

                status_text = "Status: [OK] Valid" if is_success else f"Status: [X] {err_reason or 'Incorrect'}"
                status_color = (0, 220, 0) if is_success else (0, 80, 255)
                prefix_text = f"  t={ts:.1f}s | Loc: {loc_str} | "
                cv2.putText(canvas, prefix_text, (panel_x + 20, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1, cv2.LINE_AA)
                (pw, _), _ = cv2.getTextSize(prefix_text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                cv2.putText(canvas, status_text, (panel_x + 20 + pw, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.36, status_color, 1, cv2.LINE_AA)
                py_cursor += 20
            else:
                it = item["data"]
                idx = item["idx"]
                cause = it.get("cause", "Intervention")
                act_st = it.get("active_state", "unknown")
                loc = it.get("location", {})
                loc_str = f"({loc['x']:.2f}, {loc['y']:.2f})m" if loc and "x" in loc and "y" in loc else "N/A"

                # Orange badge for intervention
                cv2.circle(canvas, (panel_x + 24, py_cursor - 4), 9, (0, 140, 255), -1)
                cv2.circle(canvas, (panel_x + 24, py_cursor - 4), 9, (255, 255, 255), 1)
                badge_t = f"I{idx}"
                (bw, bh), _ = cv2.getTextSize(badge_t, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
                cv2.putText(canvas, badge_t, (panel_x + 24 - bw // 2, py_cursor - 4 + bh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)

                int_text = f"Intervention #{idx}: {cause}"
                cv2.putText(canvas, int_text, (panel_x + 38, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)
                py_cursor += 16

                int_prefix = f"  t={ts:.1f}s | Loc: {loc_str} | "
                cv2.putText(canvas, int_prefix, (panel_x + 20, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1, cv2.LINE_AA)
                (ipw, _), _ = cv2.getTextSize(int_prefix, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                cv2.putText(canvas, f"State: {act_st}", (panel_x + 20 + ipw, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 180, 255), 1, cv2.LINE_AA)
                py_cursor += 20

    # 5. Missed Events Subsection
    if missed_transitions:
        py_cursor = max(py_cursor + 6, canvas_h - 145)
        cv2.putText(canvas, f"MISSED EVENTS ({len(missed_transitions)})", (panel_x + 16, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 165, 255), 1, cv2.LINE_AA)
        py_cursor += 15
        for m_sc in missed_transitions[:2]:
            m_state = m_sc.get("missed_state", "Unknown")
            cv2.putText(canvas, f"  * Missed {m_state} state transition", (panel_x + 16, py_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1, cv2.LINE_AA)
            py_cursor += 16

    # 6. Map Legend (Removed highway & overtake; added intervention & status)
    legend_y = canvas_h - 85
    cv2.line(canvas, (panel_x + 16, legend_y), (canvas_w - 16, legend_y), (60, 60, 60), 1)
    cv2.putText(canvas, "MAP LEGEND", (panel_x + 16, legend_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    legend_items = [
        ("Intersection", STATE_COLORS["intersection"], "circle"),
        ("Roundabout", STATE_COLORS["roundabout"], "circle"),
        ("Parking", STATE_COLORS["parking"], "circle"),
        ("Lane Keeping", STATE_COLORS["lane_keeping"], "circle"),
        ("Intervention", (0, 140, 255), "circle"),
        ("Spurious / Fail", (0, 0, 220), "cross"),
    ]

    for i, (label, col, shape) in enumerate(legend_items):
        col_x = panel_x + 18 + (i % 2) * 230
        row_y = legend_y + 34 + (i // 2) * 16
        if shape == "circle":
            cv2.circle(canvas, (col_x + 6, row_y - 4), 6, col, -1)
            cv2.circle(canvas, (col_x + 6, row_y - 4), 6, (255, 255, 255), 1)
        elif shape == "cross":
            cv2.circle(canvas, (col_x + 6, row_y - 4), 6, col, -1)
            cv2.line(canvas, (col_x + 3, row_y - 7), (col_x + 9, row_y - 1), (255, 255, 255), 1)
            cv2.line(canvas, (col_x + 3, row_y - 1), (col_x + 9, row_y - 7), (255, 255, 255), 1)
        cv2.putText(canvas, label, (col_x + 18, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"trial_{setup_id}_{scenario}_run{trial_num}.png")
    cv2.imwrite(out_path, canvas)
    return out_path


def _draw_map_badge(canvas: np.ndarray, m: Dict[str, Any], pt: tuple[int, int]) -> None:
    """Helper to draw state transition and intervention badges with borders and text."""
    kind = m["kind"]
    badge_text = m["badge"]
    if kind == "trans":
        sc = m["data"]
        to_state = sc.get("to_state", "unknown").lower()
        color = STATE_COLORS.get(to_state, DEFAULT_COLOR)
        is_success = sc.get("user_verified_success", True)
        is_verified = "user_verified_success" in sc

        fill_color = color if is_success else (0, 0, 220)
        border_color = (255, 255, 255) if is_success else (0, 0, 255)

        cv2.circle(canvas, pt, 13, (0, 0, 0), -1)
        cv2.circle(canvas, pt, 11, fill_color, -1)
        cv2.circle(canvas, pt, 11, border_color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        (bw, bh), _ = cv2.getTextSize(badge_text, font, 0.42, 1)
        cv2.putText(canvas, badge_text, (pt[0] - bw // 2, pt[1] + bh // 2), font, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, badge_text, (pt[0] - bw // 2, pt[1] + bh // 2), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        if is_verified and not is_success:
            cv2.line(canvas, (pt[0] - 6, pt[1] - 6), (pt[0] + 6, pt[1] + 6), (255, 255, 255), 2)
            cv2.line(canvas, (pt[0] - 6, pt[1] + 6), (pt[0] + 6, pt[1] - 6), (255, 255, 255), 2)
    else:
        # Intervention badge (Orange with black border and white text)
        cv2.circle(canvas, pt, 14, (0, 0, 0), -1)
        cv2.circle(canvas, pt, 12, (0, 140, 255), -1)
        cv2.circle(canvas, pt, 12, (255, 255, 255), 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (bw, bh), _ = cv2.getTextSize(badge_text, font, 0.38, 1)
        cv2.putText(canvas, badge_text, (pt[0] - bw // 2, pt[1] + bh // 2), font, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, badge_text, (pt[0] - bw // 2, pt[1] + bh // 2), font, 0.38, (255, 255, 255), 1, cv2.LINE_AA)



