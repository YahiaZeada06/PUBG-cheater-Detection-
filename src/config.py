"""Tiny helper: read configs/experiments.yaml."""
from pathlib import Path
import yaml
def load_config(path="configs/experiments.yaml"):
     with open(Path(path), "r", encoding="utf-8") as f: 
         return yaml.safe_load(f)