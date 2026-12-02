import pandas as pd
import os
import yaml
from typing import List, Tuple

from src.core.config_schema import AppConfig

class DataLoader:
    def __init__(self, config_path: str = "config.yaml"):
        if isinstance(config_path, str) and os.path.exists(config_path):
            self.app_config = AppConfig.from_yaml(config_path)
            self.config = self.app_config.to_dict()
        else:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        self.image_dir = self.config['paths']['image_dir']
        self.gt_path = self.config['paths']['ground_truth']

    def load_data(self) -> List[Tuple[str, str, str]]:
        """
        Loads ground truth CSV and returns a list of (image_path, frame_name, ground_truth_state).
        """
        df = pd.read_csv(self.gt_path)
        
        # Clean column names from BOM or surrounding whitespace
        df.columns = df.columns.str.strip().str.replace('\ufeff', '', regex=False)
        
        # Robustly locate the frame name and state columns
        frame_col = next((c for c in df.columns if c in ['frame_name', 'frame']), df.columns[0])
        state_col = next((c for c in df.columns if c in ['true_state', 'acceptable_states']), df.columns[1])
        
        data = []
        for _, row in df.iterrows():
            frame_name = row[frame_col]
            gt_state = row[state_col]
            
            # Try directly in the root image_dir
            image_path = os.path.join(self.image_dir, frame_name)
            
            # Try the class-specific subfolder (e.g. intersection, roundabout, none, parking)
            if not os.path.exists(image_path) and pd.notna(gt_state):
                image_path = os.path.join(self.image_dir, str(gt_state).lower(), frame_name)
                
            # Fallback: Search recursively in all subdirectories of image_dir
            if not os.path.exists(image_path):
                for root, dirs, files in os.walk(self.image_dir):
                    if frame_name in files:
                        image_path = os.path.join(root, frame_name)
                        break
            
            if os.path.exists(image_path):
                data.append((image_path, frame_name, gt_state))
            else:
                print(f"Warning: Image not found at {os.path.join(self.image_dir, frame_name)}")
        return data