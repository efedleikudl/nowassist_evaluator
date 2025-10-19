"""Pragmatic consistency metrics using NLI analysis"""

import numpy as np
from typing import Dict, Any
from transformers import pipeline


class PragmaticMetrics:
    """Handles pragmatic consistency computation using NLI"""
    
    def __init__(self, config: Dict, device: str):
        self.config = config
        self.device = device
        self.nli_pipeline = None
    
    def _get_nli_pipeline(self):
        """Lazy load NLI pipeline"""
        if self.nli_pipeline is None:
            nli_config = self.config['nli_settings']
            # Use the same device as evaluator initialization
            if self.device.startswith("cuda"):
                device_id = 0
                device_name = "cuda:0"
            else:
                device_id = -1
                device_name = "cpu"
            
            self.nli_pipeline = pipeline(
                "text-classification",
                model=nli_config['model'],
                device=device_id,
                return_all_scores=True
            )
            print(f"NLI pipeline loaded on: {device_name}")
        return self.nli_pipeline
    
    def _compute_nli_chunk(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """Compute NLI for a single text chunk"""
        try:
            nli = self._get_nli_pipeline()
            max_length = self.config['nli_settings']['max_input_length']
            
            # Truncate inputs to model limits
            premise_truncated = premise[:max_length]
            hypothesis_truncated = hypothesis[:max_length]
            
            # Use proper text pair format for XNLI models
            result = nli({"text": premise_truncated, "text_pair": hypothesis_truncated})
            
            # Handle return_all_scores=True format - result is list of lists for each input
            if isinstance(result, list) and len(result) > 0:
                # Extract the first (and only) example's scores - result[0] is the list of label scores
                scores_list = result[0] if isinstance(result[0], list) else result
                
                # Create mapping of all scores
                score_map = {}
                for item in scores_list:
                    label_normalized = item['label'].upper()
                    score_map[label_normalized] = item['score']
                
                # Robust label mapping - handle various label formats
                entail_p = score_map.get('ENTAILMENT', score_map.get('ENTAIL', 0.0))
                neutral_p = score_map.get('NEUTRAL', 0.0)
                contra_p = score_map.get('CONTRADICTION', score_map.get('CONTRADICT', 0.0))
                
                # Determine primary label
                max_score = max(entail_p, neutral_p, contra_p)
                if entail_p == max_score:
                    primary_label = "ENTAILED"
                elif contra_p == max_score:
                    primary_label = "CONTRADICTED"
                else:
                    primary_label = "NEUTRAL"
                
                return {
                    "entail_p": entail_p,
                    "neutral_p": neutral_p,
                    "contra_p": contra_p,
                    "label": primary_label
                }
            else:
                # Fallback for unexpected format
                return {
                    "entail_p": 0.0,
                    "neutral_p": 1.0,
                    "contra_p": 0.0,
                    "label": "NEUTRAL",
                    "error": "unexpected_result_format"
                }
        except Exception as e:
            return {
                "entail_p": 0.0,
                "neutral_p": 1.0,
                "contra_p": 0.0,
                "label": "NEUTRAL",
                "error": str(e)[:100]
            }
    
    def compute_pragmatic_consistency(self, source: str, generated: str) -> Dict[str, Any]:
        """Compute pragmatic consistency using chunked NLI analysis"""
        if not source or not generated:
            return {
                "score": 0.5,
                "confidence": 0.0,
                "method": "empty_input",
                "evidence": {},
                "confidence_factors": ["missing_text"]
            }
        
        chunk_size = self.config['nli_settings']['chunk_size']
        evidence = {}
        confidence_factors = []
        
        # Split source into chunks
        source_chunks = [source[i:i+chunk_size] for i in range(0, len(source), chunk_size)]
        chunk_results = []
        
        # Analyze each chunk
        for i, chunk in enumerate(source_chunks):
            if not chunk.strip():
                continue
            
            try:
                nli_result = self._compute_nli_chunk(chunk, generated)
                chunk_results.append(nli_result)
                evidence[f'chunk_{i}'] = {
                    'entail_p': nli_result['entail_p'],
                    'contra_p': nli_result['contra_p'],
                    'label': nli_result['label']
                }
            except Exception as e:
                confidence_factors.append(f"chunk_{i}_error")
        
        if not chunk_results:
            return {
                "score": 0.5,
                "confidence": 0.0,
                "method": "nli_failed",
                "evidence": {},
                "confidence_factors": confidence_factors + ["no_valid_chunks"]
            }
        
        # Aggregate results
        entail_scores = [r['entail_p'] for r in chunk_results]
        contra_scores = [r['contra_p'] for r in chunk_results]
        
        max_entail = max(entail_scores)
        max_contra = max(contra_scores)
        avg_entail = np.mean(entail_scores)
        avg_contra = np.mean(contra_scores)
        
        # Compute pragmatic consistency score
        contra_threshold = self.config['nli_settings']['contradiction_threshold']
        entail_threshold = self.config['nli_settings']['entailment_threshold']
        
        if max_entail > 0.7:
            # Strong entailment detected
            score = 0.8 + (max_entail - 0.7) * 0.67
        elif max_contra > contra_threshold:
            # Strong contradiction detected
            score = 0.4 - (max_contra - contra_threshold) * 0.75
        elif avg_entail > entail_threshold:
            # Moderate entailment
            score = 0.6 + (avg_entail - entail_threshold) * 0.5
        else:
            # Neutral case
            score = 0.5 + (avg_entail - avg_contra) * 0.3
        
        score = max(0.0, min(1.0, score))
        
        # Compute confidence based on signal strength and consistency
        signal_strength = abs(max_entail - max_contra)
        consistency = 1.0 - np.std(entail_scores) if len(entail_scores) > 1 else 0.8
        confidence = min(0.95, signal_strength * 0.6 + consistency * 0.4)
        
        return {
            "score": score,
            "confidence": confidence,
            "method": "chunked_nli",
            "evidence": {
                "max_entailment": max_entail,
                "max_contradiction": max_contra,
                "avg_entailment": avg_entail,
                "avg_contradiction": avg_contra,
                "chunks_analyzed": len(chunk_results),
                "signal_strength": signal_strength,
                "consistency": consistency
            },
            "confidence_factors": confidence_factors
        }