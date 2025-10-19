"""File operations and data loading utilities"""

import os
import pandas as pd
from typing import Dict


class FileHandler:
    """Handles file operations and data loading"""
    
    @staticmethod
    def load_case(csv_path: str, case_id: str, case_id_col: str) -> Dict:
        """Load case data from CSV"""
        df = pd.read_csv(csv_path, encoding='utf-8', on_bad_lines='skip')
        
        case_row = df[df[case_id_col] == case_id]
        if case_row.empty:
            raise ValueError(f"Case ID '{case_id}' not found in CSV")
        
        return case_row.iloc[0].to_dict()
    
    @staticmethod
    def load_text_file(file_path: str) -> str:
        """Load text content from file"""
        if not file_path or not os.path.exists(file_path):
            return ""
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception:
            return ""