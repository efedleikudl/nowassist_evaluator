"""Lexical overlap metrics using ROUGE and BLEU"""

import numpy as np
from typing import Dict, Any
from rouge_score import rouge_scorer
import sacrebleu


class LexicalMetrics:
    """Handles lexical overlap computation"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def compute_lexical_metrics(self, generated: str, reference: str) -> Dict[str, Any]:
        """Compute lexical overlap metrics (ROUGE, BLEU)"""
        metrics = {}
        
        if not generated or not reference:
            return {
                "score": 0.0,
                "confidence": 0.0,
                "methods": {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "bleu": 0.0}
            }
        
        # ROUGE scores
        try:
            rouge_scores = self.rouge_scorer_obj.score(reference, generated)
            metrics['rouge1'] = rouge_scores['rouge1'].fmeasure
            metrics['rouge2'] = rouge_scores['rouge2'].fmeasure
            metrics['rougeL'] = rouge_scores['rougeL'].fmeasure
        except Exception:
            metrics.update({'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0})
        
        # BLEU score
        try:
            bleu = sacrebleu.sentence_bleu(generated, [reference])
            metrics['bleu'] = min(bleu.score / 100.0, 1.0)
        except Exception:
            metrics['bleu'] = 0.0
        
        # Aggregate score and confidence
        scores = list(metrics.values())
        avg_score = np.mean(scores)
        
        # Confidence based on score variance (low variance = high confidence)
        if len(scores) > 1:
            score_variance = np.var(scores)
            confidence = max(0.3, 1.0 - score_variance * 2)
        else:
            confidence = 0.5
        
        return {
            "score": avg_score,
            "confidence": confidence,
            "methods": metrics
        }