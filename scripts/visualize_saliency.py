"""
scripts/visualize_saliency.py

Utility script to generate side-by-side visual comparisons of Raw Frames vs.
Soft Saliency Attenuation and Attenuation Difference Heatmaps for thesis figures and reports.

Usage:
    # Run default 3-scene comparison (Roundabout, Intersection, Parking)
    python scripts/visualize_saliency.py

    # Specify custom output path
    python scripts/visualize_saliency.py --output results/saliency_comparison.jpg

    # Visualize N random frames from data/
    python scripts/visualize_saliency.py --random 4 --output results/random_saliency.jpg

    # Custom hyperparameters
    python scripts/visualize_saliency.py --gamma 0.5 --floor 0.2
"""

import os
import sys
import argparse
import glob
import random
import cv2
import numpy as np

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.core.preprocessor import Preprocessor


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Raw vs. Saliency Comparison Figures")
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="docs/saliency_comparison.jpg",
        help="Path to save the output comparison image."
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=640,
        help="Target resize width/dimension."
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.7,
        help="Saliency contrast exponent gamma (<1.0 boosts mid-tones)."
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=0.1,
        help="Minimum brightness retention floor [0.0 - 1.0]."
    )
    parser.add_argument(
        "--random", "-r",
        type=int,
        default=0,
        help="Pick N random images from data/ directory instead of standard presets."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 1. Initialize preprocessors
    prep_raw = Preprocessor({
        "target_size": args.target_size,
        "include_raw": True,
        "include_saliency": False,
        "include_cropped": False
    })
    prep_sal = Preprocessor({
        "target_size": args.target_size,
        "include_raw": False,
        "include_saliency": True,
        "include_cropped": False,
        "saliency_gamma": args.gamma,
        "saliency_floor": args.floor
    })

    # 2. Select images
    if args.random > 0:
        all_imgs = glob.glob("data/**/*.jpg", recursive=True) + glob.glob("data/**/*.png", recursive=True)
        if not all_imgs:
            print("Error: No images found in data/")
            sys.exit(1)
        selected_images = [(p, os.path.basename(os.path.dirname(p)).upper()) for p in random.sample(all_imgs, min(args.random, len(all_imgs)))]
    else:
        selected_images = [
            ("data/vlm_evaluation_set/roundabout/20250624_081017_000_color.jpg", "ROUNDABOUT"),
            ("data/vlm_evaluation_set/intersection/20250624_080415_923_color.jpg", "INTERSECTION"),
            ("data/vlm_evaluation_set/parking/20250624_080511_889_color.jpg", "PARKING")
        ]

    font = cv2.FONT_HERSHEY_DUPLEX

    def create_row(img_path, class_label):
        orig = cv2.imread(img_path)
        if orig is None:
            print(f"Warning: Could not read {img_path}")
            return None
            
        raw_img = prep_raw.process(orig)[0]
        sal_img = prep_sal.process(orig)[0]
        
        # Calculate attenuation difference map
        diff = cv2.absdiff(raw_img, sal_img)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        diff_heatmap = cv2.applyColorMap(diff_gray * 3, cv2.COLORMAP_MAGMA)  # Boost brightness for contrast
        
        def label_panel(img, text, subtext=""):
            p = img.copy()
            cv2.rectangle(p, (0, 0), (p.shape[1], 42), (20, 20, 20), -1)
            cv2.putText(p, text, (10, 20), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            if subtext:
                cv2.putText(p, subtext, (10, 36), font, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
            return p

        p1 = label_panel(raw_img, f"1. Raw Frame ({class_label})", "Full original RGB context")
        p2 = label_panel(sal_img, f"2. Soft Saliency (gamma={args.gamma}, floor={args.floor})", "High-contrast features prioritized")
        p3 = label_panel(diff_heatmap, "3. Attenuation Difference", "Brighter = More background suppression")
        
        return np.hstack([p1, p2, p3])

    rows = []
    for path, label in selected_images:
        if os.path.exists(path):
            row = create_row(path, label)
            if row is not None:
                rows.append(row)
        else:
            print(f"Notice: Image not found at {path}, skipping.")

    if not rows:
        print("Error: No images were processed.")
        sys.exit(1)

    composite = np.vstack(rows)
    
    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    cv2.imwrite(args.output, composite)
    print(f"✓ Visual comparison figure saved successfully to: {args.output}")


if __name__ == "__main__":
    main()
