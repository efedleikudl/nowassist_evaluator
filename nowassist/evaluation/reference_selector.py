"""Reference selection and quality assessment"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import nltk
from nltk.tokenize import sent_tokenize


class ReferenceSelector:
    """Handles reference selection and quality assessment"""
    
    def __init__(self, config: Dict):
        self.config = config
    
    def assess_reference_quality(self, reference: str, language: str = "de") -> Tuple[str, float, Dict]:
        """Assess reference quality using standardized grading criteria (A, B, C, F)"""
        if not reference or len(reference.strip()) < 10:
            return "F", 0.1, {"reason": "too_short", "length": len(reference)}
        
        # Analysis metrics
        analysis = {
            "length": len(reference),
            "word_count": len(reference.split()),
            "sentence_count": len(sent_tokenize(reference, language="german")),
            "avg_sentence_length": 0,
            "structure_markers_found": 0,
            "language_match": False,
            "content_richness": 0
        }
        
        # Calculate average sentence length
        sentences = sent_tokenize(reference, language="german")
        if sentences:
            analysis["avg_sentence_length"] = np.mean([len(s.split()) for s in sentences])
        
        # Structure assessment
        structure_markers = {
            'de': ['problem:', 'issue:', 'lösung:', 'ursache:', 'schritte:', 'beschreibung:', 
                   'zusammenfassung:', 'details:', 'analyse:', 'behebung:', 'anleitung:'],
            'en': ['problem:', 'issue:', 'solution:', 'cause:', 'steps:', 'description:',
                   'summary:', 'details:', 'analysis:', 'resolution:', 'procedure:']
        }
        
        markers = structure_markers.get(language, structure_markers['en'])
        analysis["structure_markers_found"] = sum(1 for marker in markers if marker in reference.lower())
        
        # Language matching assessment
        if language == "de":
            german_indicators = ['der', 'die', 'das', 'und', 'ist', 'mit', 'von', 'zu', 'auf', 'für']
            german_count = sum(1 for word in german_indicators if word in reference.lower())
            analysis["language_match"] = german_count >= 3
        else:
            analysis["language_match"] = True  # Default for non-German
        
        # Content richness (vocabulary diversity)
        words = reference.lower().split()
        if words:
            analysis["content_richness"] = len(set(words)) / len(words)
        
        # Apply standardized grading criteria
        quality_grades = self.config['reference_selection']['quality_grades']
        
        # Grade A: Excellent
        if (analysis["length"] >= quality_grades["A"]["min_length"] and
            analysis["structure_markers_found"] >= quality_grades["A"]["structure_markers_required"] and
            analysis["avg_sentence_length"] >= quality_grades["A"]["min_sentence_length"] and
            analysis["language_match"] and
            analysis["content_richness"] > 0.7):
            return "A", quality_grades["A"]["confidence"], analysis
        
        # Grade B: Good  
        elif (analysis["length"] >= quality_grades["B"]["min_length"] and
              (analysis["structure_markers_found"] >= quality_grades["B"]["structure_markers_required"] or
               analysis["avg_sentence_length"] >= quality_grades["B"]["min_sentence_length"]) and
              analysis["content_richness"] > 0.6):
            return "B", quality_grades["B"]["confidence"], analysis
        
        # Grade C: Satisfactory
        elif (analysis["length"] >= quality_grades["C"]["min_length"] and
              analysis["avg_sentence_length"] >= quality_grades["C"]["min_sentence_length"]):
            return "C", quality_grades["C"]["confidence"], analysis
        
        # Grade F: Inadequate
        else:
            return "F", quality_grades["F"]["confidence"], analysis
    
    def select_best_reference(self, case_data: Dict, ensemble_top_k: int = 1) -> Tuple[str, List[str], Dict]:
        """
        Select the highest quality reference(s) using standardized grading with ensemble support
        
        Returns:
          composite_reference_text,
          selected_columns (in order of quality),
          assessments (per column)
        """
        reference_cols = self.config['columns']['reference_cols']
        lang = self.config.get('language', 'de')
        min_len_global = self.config['reference_selection'].get('min_length', 50)

        candidates = {}
        assessments = {}

        # Helper: grade rank
        grade_rank = {'A': 3, 'B': 2, 'C': 1, 'F': 0}

        # Collect & assess
        for col in reference_cols:
            if col in case_data and pd.notna(case_data[col]):
                txt = str(case_data[col]).strip()
                if len(txt) >= min_len_global:
                    grade, conf, analysis = self.assess_reference_quality(txt, lang)
                    candidates[col] = txt
                    assessments[col] = {'grade': grade, 'confidence': conf, 'analysis': analysis}

        if not candidates:
            return "", [], {}

        # Sort by: grade desc, confidence desc, length desc, structure_markers desc, content_richness desc
        def sort_key(col):
            a = assessments[col]
            an = a['analysis']
            return (
                grade_rank.get(a['grade'], 0),
                a['confidence'],
                an.get('length', 0),
                an.get('structure_markers_found', 0),
                an.get('content_richness', 0.0),
                1 if an.get('language_match', False) else 0,
            )

        ordered_cols = sorted(candidates.keys(), key=sort_key, reverse=True)

        # Build composite (top-k) reference
        k = max(1, int(ensemble_top_k))
        chosen_cols = ordered_cols[:k]
        if k == 1:
            composite = candidates[chosen_cols[0]]
        else:
            # Concatenate with a visible separator to reduce accidental token blending
            composite = ("\n\n---\n\n").join([candidates[c] for c in chosen_cols])

        return composite, chosen_cols, assessments