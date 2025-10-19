"""Main evaluator orchestrating all evaluation components"""

import os
import uuid
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import torch
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords

from ..config import ConfigLoader
from ..utils import FileHandler, OutputFormatter
from .reference_selector import ReferenceSelector
from .metrics import SemanticMetrics, PragmaticMetrics, LexicalMetrics, StructuralMetrics

warnings.filterwarnings('ignore')

# Download NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')


class NowAssistEvaluator:
    """Production evaluator with comprehensive quality assessment framework"""
    
    def __init__(self, config_file: Optional[str] = "config.json"):
        """Initialize evaluator with consolidated configuration"""
        self.config = ConfigLoader.load_config(config_file)
        
        # Initialize models and components with GPU detection
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            # Test GPU functionality despite compatibility warnings
            try:
                test_tensor = torch.tensor([1.0]).to("cuda:0")
                self.device = "cuda:0"
                print(f"Evaluator initialized with device: cuda:0 (GPU forced)")
            except Exception as e:
                print(f"GPU test failed: {e}")
                self.device = "cpu"
                print(f"Evaluator initialized with device: cpu (GPU fallback)")
        else:
            self.device = "cpu"
            print(f"Evaluator initialized with device: cpu (no CUDA)")
        
        # Load language-specific stop words
        language = self.config.get('language', 'de')
        try:
            if language == 'de':
                self.stop_words = set(stopwords.words('german'))
            else:
                self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('german'))
        
        # Initialize components
        self.reference_selector = ReferenceSelector(self.config)
        self.semantic_metrics = SemanticMetrics(self.config, self.stop_words, self.device)
        self.pragmatic_metrics = PragmaticMetrics(self.config, self.device)
        self.lexical_metrics = LexicalMetrics(self.config)
        self.structural_metrics = StructuralMetrics(self.config)
        self.file_handler = FileHandler()
        self.output_formatter = OutputFormatter()
    
    def compute_penalties(self, pragmatic_result: Dict) -> Tuple[float, Dict]:
        """Compute penalties based on pragmatic analysis"""
        penalty_config = self.config['penalty_system']
        evidence = pragmatic_result.get('evidence', {})
        confidence = pragmatic_result.get('confidence', 0.5)
        
        penalties = {}
        total_penalty = 0.0
        
        max_contra = evidence.get('max_contradiction', 0)
        avg_entail = evidence.get('avg_entailment', 0)
        
        # Apply penalties with double jeopardy avoidance
        if penalty_config.get('avoid_double_jeopardy', True):
            # Determine primary issue
            if max_contra > penalty_config['contradiction']['evidence_threshold']:
                # Strong contradiction - apply contradiction penalty only
                base_penalty = penalty_config['contradiction']['base_penalty']
                if penalty_config['contradiction']['confidence_scaling']:
                    penalty = base_penalty * confidence
                else:
                    penalty = base_penalty
                penalties['contradiction'] = penalty
                total_penalty += penalty
                
            elif avg_entail < penalty_config['low_entailment']['threshold']:
                # Low entailment without strong contradiction
                penalty = penalty_config['low_entailment']['base_penalty']
                penalties['low_entailment'] = penalty
                total_penalty += penalty
        else:
            # Original approach (both penalties possible)
            if max_contra > penalty_config['contradiction']['evidence_threshold']:
                base_penalty = penalty_config['contradiction']['base_penalty']
                penalty = base_penalty * confidence if penalty_config['contradiction']['confidence_scaling'] else base_penalty
                penalties['contradiction'] = penalty
                total_penalty += penalty
            
            if avg_entail < penalty_config['low_entailment']['threshold']:
                penalty = penalty_config['low_entailment']['base_penalty']
                penalties['low_entailment'] = penalty
                total_penalty += penalty
        
        return total_penalty, penalties
    
    def evaluate(self, csv_path: str, case_id: str, generated_file: str,
                 task: str, draft_file: Optional[str] = None,
                 sn_model_tag: str = "Azure ChatGPT") -> Dict[str, Any]:
        """Main evaluation function"""
        
        # Load inputs
        case_data = self.file_handler.load_case(csv_path, case_id, self.config['columns']['case_id_col'])
        generated_text = self.file_handler.load_text_file(generated_file)
        
        if not generated_text:
            return {
                'error': 'empty_generated_text',
                'case_id': case_id,
                'final_score': 0.0,
                'timestamp': datetime.now().isoformat()
            }
        
        # Initialize results
        results = {
            'timestamp': datetime.now().isoformat(),
            'version': self.config['version'],
            'run_id': str(uuid.uuid4()),
            'case_id': case_id,
            'task': task,
            'language': self.config.get('language', 'de'),
            'sn_model_tag': sn_model_tag,
            'nli_model_tag': self.config['nli_settings']['model'],
            'generated_length': len(generated_text),
            'generated_word_count': len(generated_text.split())
        }
        
        # Handle draft override for email tasks
        reference_override = None
        if task == "email" and draft_file:
            reference_override = self.file_handler.load_text_file(draft_file)
        
        # Select best reference with ensemble support (default top-k=1)
        if reference_override:
            best_reference, ref_columns, all_assessments = reference_override, ["draft"], {}
        else:
            best_reference, ref_columns, all_assessments = self.reference_selector.select_best_reference(case_data, ensemble_top_k=1)
        
        if not best_reference:
            results.update({
                'error': 'no_suitable_reference',
                'final_score': 0.0,
                'reference_assessments': all_assessments
            })
            return results
        
        results['selected_reference_column'] = "|".join(ref_columns)
        # Handle draft override case where all_assessments is empty
        if reference_override and ref_columns == ["draft"]:
            results['selected_reference_grade'] = "DRAFT"
        else:
            results['selected_reference_grade'] = all_assessments[ref_columns[0]]['grade']
        results['reference_assessments'] = {k: {'grade': v['grade'], 'confidence': v['confidence']} 
                                          for k, v in all_assessments.items()}
        
        # Build source text for NLI analysis
        source_text = ""
        for field in self.config['columns']['source_builder_fields']:
            if field in case_data and pd.notna(case_data[field]):
                source_text += str(case_data[field]) + "\n\n"
        
        # Compute tier evaluations
        tier_results = {}
        
        # 1. Semantic Tier
        semantic_result = self.semantic_metrics.compute_semantic_similarity(
            generated_text, best_reference, self.config['language']
        )
        tier_results['semantic'] = semantic_result
        
        # 2. Pragmatic Tier
        pragmatic_result = self.pragmatic_metrics.compute_pragmatic_consistency(source_text, generated_text)
        tier_results['pragmatic'] = pragmatic_result
        
        # 3. Lexical Tier
        lexical_result = self.lexical_metrics.compute_lexical_metrics(generated_text, best_reference)
        tier_results['lexical'] = lexical_result
        
        # 4. Structural Tier
        structural_result = self.structural_metrics.compute_structural_score(generated_text, task)
        tier_results['structural'] = structural_result
        
        # Compute weighted composite score using improved formula
        tier_cfg = self.config['evaluation_tiers']
        
        num = 0.0
        den_w = 0.0
        num_conf = 0.0
        
        for name, res in tier_results.items():
            tier_config = tier_cfg.get(name, {})
            
            # Get task-specific weight, fallback to default 0.25
            if 'task_weights' in tier_config and task in tier_config['task_weights']:
                w = tier_config['task_weights'][task]
            else:
                w = tier_config.get('weight', 0.25)  # Legacy fallback
            
            s = res['score']
            c = res['confidence']
            num      += w * c * s
            den_w    += w
            num_conf += w * c
        
        raw_cqi        = num / max(1e-8, num_conf)      # with normalized weights this is just `num`
        avg_confidence = num_conf / max(1e-8, den_w)
        
        # Apply penalties
        total_penalty, penalty_details = self.compute_penalties(pragmatic_result)
        final_cqi = max(0.0, raw_cqi - total_penalty)
        
        # Confidence level categorization
        conf_levels = self.config['confidence_calculation']['confidence_levels']
        if avg_confidence >= conf_levels['high']:
            confidence_level = 'high'
        elif avg_confidence >= conf_levels['medium']:
            confidence_level = 'medium'
        else:
            confidence_level = 'low'
        
        # Quality warnings
        warnings = []
        quality_thresholds = self.config['quality_thresholds']
        
        if avg_confidence < quality_thresholds['minimum_evaluation_confidence']:
            warnings.append('low_evaluation_confidence')
        
        if results['selected_reference_grade'] == 'F':
            warnings.append('inadequate_reference_quality')
        
        if not tier_results['semantic']['score'] or tier_results['semantic']['score'] == 0:
            warnings.append('missing_semantic_evaluation')
        
        # Compile evaluation results
        results.update({
            'tier_results': tier_results,
            'raw_cqi': raw_cqi,
            'total_penalty': total_penalty,
            'penalty_details': penalty_details,
            'final_cqi': final_cqi,
            'evaluation_confidence': avg_confidence,
            'confidence_level': confidence_level,
            'quality_warnings': warnings,
            'methodology_features': [
                'standardized_reference_grading',
                'confidence_quantification',
                'double_jeopardy_avoidance',
                'multi_tier_evaluation'
            ]
        })
        
        return results
    
    # Delegate output methods to OutputFormatter
    def save_results(self, results: Dict, output_path: str):
        """Save evaluation results to CSV"""
        return self.output_formatter.save_results(results, output_path)
    
    def save_results_flat(self, results: dict, flat_csv_path: str = "results_flat.csv") -> str:
        """Save evaluation results to flat CSV with only scalar columns"""
        return self.output_formatter.save_results_flat(results, flat_csv_path)
    
    def save_tiers_long(self, results: dict, tiers_csv_path: str = "results_tiers.csv") -> str:
        """Save tier results in long format for per-tier analysis"""
        return self.output_formatter.save_tiers_long(results, tiers_csv_path)