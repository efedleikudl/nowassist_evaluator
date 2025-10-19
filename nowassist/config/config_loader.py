"""Configuration loading and validation"""

import os
import json
from typing import Dict, Optional


class ConfigLoader:
    """Handles configuration loading and validation"""
    
    @staticmethod
    def load_config(config_file: Optional[str] = "config.json") -> Dict:
        """Load and validate configuration - config file is required"""
        if not config_file or not os.path.exists(config_file):
            raise ValueError(
                f"Configuration file '{config_file}' is required but not found. "
                "Please provide a valid config file path (e.g., config.json)"
            )
        
        with open(config_file, 'r', encoding='utf-8') as f:
            return json.load(f)