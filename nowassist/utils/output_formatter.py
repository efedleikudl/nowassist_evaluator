"""Output formatting and CSV generation utilities"""

import json
import os
import pandas as pd
from typing import Dict


class OutputFormatter:
    """Handles output formatting and CSV generation"""
    
    @staticmethod
    def save_results(results: Dict, output_path: str):
        """Save evaluation results to CSV"""
        def _jsonify(o):
            import numpy as _np
            if isinstance(o, dict):
                return {k: _jsonify(v) for k,v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_jsonify(x) for x in o]
            if isinstance(o, (_np.floating, _np.integer)):
                return float(o)
            return o

        safe = results.copy()
        for k in ["reference_assessments","tier_results","penalty_details"]:
            if k in safe:
                safe[k] = json.dumps(_jsonify(safe[k]), ensure_ascii=False)
        
        df_results = pd.DataFrame([safe])
        
        if os.path.exists(output_path):
            df_existing = pd.read_csv(output_path)
            df_combined = pd.concat([df_existing, df_results], ignore_index=True)
        else:
            df_combined = df_results
        
        df_combined.to_csv(output_path, index=False)
        return output_path
    
    @staticmethod
    def _flatten_for_csv(results: dict) -> dict:
        """Flatten nested results dict to scalar values for CSV output"""
        t = (results.get("tier_results") or {})
        sem  = (t.get("semantic") or {})
        prag = (t.get("pragmatic") or {})
        lex  = (t.get("lexical") or {})
        stru = (t.get("structural") or {})

        sem_m = (sem.get("methods") or {})
        lex_m = (lex.get("methods") or {})
        evid  = (prag.get("evidence") or prag.get("evidence_summary") or {})
        stru_m= (stru.get("metrics") or {})

        pen = (results.get("penalty_details") or {})
        sig = (results.get("signatures") or {})
        prov= (results.get("provenance") or {})

        return {
            "timestamp": results.get("timestamp"),
            "version": results.get("version"),
            "run_id": results.get("run_id"),
            "case_id": results.get("case_id"),
            "task": results.get("task"),
            "language": results.get("language"),
            "sn_model_tag": results.get("sn_model_tag"),
            "nli_model_tag": results.get("nli_model_tag"),

            "final_cqi": results.get("final_cqi"),
            "raw_cqi": results.get("raw_cqi"),
            "total_penalty": results.get("total_penalty"),
            "penalty_contradiction": pen.get("contradiction", 0.0),

            "evaluation_confidence": results.get("evaluation_confidence"),
            "confidence_level": results.get("confidence_level"),

            "reference_selected_column": results.get("selected_reference_column"),
            "reference_selected_grade": results.get("selected_reference_grade"),

            "tier_semantic_score": sem.get("score"),
            "tier_semantic_confidence": sem.get("confidence"),
            "tier_pragmatic_score": prag.get("score"),
            "tier_pragmatic_confidence": prag.get("confidence"),
            "tier_lexical_score": lex.get("score"),
            "tier_lexical_confidence": lex.get("confidence"),
            "tier_structural_score": stru.get("score"),
            "tier_structural_confidence": stru.get("confidence"),

            "rouge1": lex_m.get("rouge1"),
            "rouge2": lex_m.get("rouge2"),
            "rougeL": lex_m.get("rougeL"),
            "bleu":   lex_m.get("bleu"),

            "bertscore": sem_m.get("bertscore"),
            "tfidf_cosine": sem_m.get("tfidf_cosine"),

            "nli_max_entailment": evid.get("max_entailment"),
            "nli_max_contradiction": evid.get("max_contradiction"),
            "nli_avg_entailment": evid.get("avg_entailment"),
            "nli_avg_contradiction": evid.get("avg_contradiction"),
            "nli_chunks_analyzed": evid.get("chunks_analyzed"),
            "nli_signal_strength": evid.get("signal_strength"),
            "nli_consistency": evid.get("consistency"),

            "struct_word_count": stru_m.get("word_count"),
            "struct_sentence_count": stru_m.get("sentence_count"),
        }

    @staticmethod
    def save_results_flat(results: dict, flat_csv_path: str = "results_flat.csv") -> str:
        """Save evaluation results to flat CSV with only scalar columns"""
        row = OutputFormatter._flatten_for_csv(results)
        df = pd.DataFrame([row])
        
        if os.path.exists(flat_csv_path):
            df.to_csv(flat_csv_path, mode="a", header=False, index=False, encoding='utf-8')
        else:
            df.to_csv(flat_csv_path, index=False, encoding='utf-8')
        
        return flat_csv_path

    @staticmethod
    def save_tiers_long(results: dict, tiers_csv_path: str = "results_tiers.csv") -> str:
        """Save tier results in long format for per-tier analysis"""
        t = (results.get("tier_results") or {})
        rows = []
        
        for tier_name in ["semantic","pragmatic","lexical","structural"]:
            d = (t.get(tier_name) or {})
            rows.append({
                "run_id": results.get("run_id"),
                "case_id": results.get("case_id"),
                "task": results.get("task"),
                "tier": tier_name,
                "score": d.get("score"),
                "confidence": d.get("confidence"),
            })
        
        df = pd.DataFrame(rows)
        
        if os.path.exists(tiers_csv_path):
            df.to_csv(tiers_csv_path, mode="a", header=False, index=False, encoding='utf-8')
        else:
            df.to_csv(tiers_csv_path, index=False, encoding='utf-8')
        
        return tiers_csv_path