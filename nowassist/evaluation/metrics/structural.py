"""Structural compliance metrics for task-specific requirements"""

from typing import Dict, Any
import nltk
from nltk.tokenize import sent_tokenize


class StructuralMetrics:
    """Handles task-specific structural compliance"""
    
    def __init__(self, config: Dict):
        self.config = config
    
    def compute_structural_score(self, generated: str, task: str) -> Dict[str, Any]:
        """Compute task-specific structural compliance"""
        if task not in self.config['task_specific']:
            return {"score": 0.5, "confidence": 0.4, "metrics": {}}
        
        task_config = self.config['task_specific'][task]
        metrics = {}
        
        if task == 'summary':
            word_count = len(generated.split())
            sentence_count = len(sent_tokenize(generated, language="german"))
            
            # Check word count range
            word_range = task_config['optimal_word_range']
            if word_range[0] <= word_count <= word_range[1]:
                metrics['word_count_score'] = 1.0
            elif word_count < word_range[0] * 0.7 or word_count > word_range[1] * 1.5:
                metrics['word_count_score'] = 0.3
            else:
                metrics['word_count_score'] = 0.7
            
            # Check sentence count range
            sentence_range = task_config['optimal_sentence_range']
            if sentence_range[0] <= sentence_count <= sentence_range[1]:
                metrics['sentence_count_score'] = 1.0
            elif sentence_count < sentence_range[0] or sentence_count > sentence_range[1] * 1.5:
                metrics['sentence_count_score'] = 0.5
            else:
                metrics['sentence_count_score'] = 0.8
            
            # Aggregate
            structure_weight = task_config['structure_weight']
            score = (metrics['word_count_score'] * structure_weight + 
                    metrics['sentence_count_score'] * (1 - structure_weight))
            
            metrics.update({
                'word_count': word_count,
                'sentence_count': sentence_count,
                'optimal_word_range': word_range,
                'optimal_sentence_range': sentence_range
            })
        
        elif task == 'email':
            word_count = len(generated.split())
            sentence_count = len(sent_tokenize(generated, language="german"))
            lines = generated.strip().split('\n')
            
            # Check for greeting
            has_greeting = False
            for greeting in task_config['german_greetings']:
                if greeting.lower() in generated.lower()[:200]:  # Check first 200 chars
                    has_greeting = True
                    break
            metrics['has_greeting'] = has_greeting
            metrics['greeting_score'] = 1.0 if has_greeting else 0.0
            
            # Check for closing
            has_closing = False
            for closing in task_config['german_closings']:
                if closing.lower() in generated.lower()[-200:]:  # Check last 200 chars
                    has_closing = True
                    break
            metrics['has_closing'] = has_closing
            metrics['closing_score'] = 1.0 if has_closing else 0.0
            
            # Check subject-like first line (reasonable length)
            first_line_length = len(lines[0]) if lines else 0
            subject_score = 1.0 if 10 <= first_line_length <= 80 else 0.5
            metrics['subject_score'] = subject_score
            metrics['first_line_length'] = first_line_length
            
            # Check word count range
            word_range = task_config['optimal_word_range']
            if word_range[0] <= word_count <= word_range[1]:
                metrics['word_count_score'] = 1.0
            elif word_count < word_range[0] * 0.7 or word_count > word_range[1] * 1.5:
                metrics['word_count_score'] = 0.3
            else:
                metrics['word_count_score'] = 0.7
            
            # Aggregate using formality_weight vs content_weight
            formality_weight = task_config['formality_weight']
            content_weight = task_config['content_weight']
            
            formality_score = (metrics['greeting_score'] + metrics['closing_score'] + metrics['subject_score']) / 3
            content_score = metrics['word_count_score']
            
            score = formality_score * formality_weight + content_score * content_weight
            
            metrics.update({
                'word_count': word_count,
                'sentence_count': sentence_count,
                'formality_score': formality_score,
                'content_score': content_score,
                'optimal_word_range': word_range
            })
        
        elif task == 'kb':
            word_count = len(generated.split())
            sentence_count = len(sent_tokenize(generated, language="german"))
            text_lower = generated.lower()
            
            # Check for required sections
            required_sections = task_config['required_sections']
            section_markers = task_config['german_section_markers']
            
            sections_found = {}
            for section in required_sections:
                found = False
                if section in section_markers:
                    for marker in section_markers[section]:
                        if marker.lower() in text_lower:
                            found = True
                            break
                sections_found[section] = found
            
            required_coverage = sum(sections_found.values()) / len(required_sections)
            metrics['required_sections_found'] = sections_found
            metrics['required_coverage'] = required_coverage
            
            # Check for optional sections
            optional_sections = task_config.get('optional_sections', [])
            optional_found = {}
            for section in optional_sections:
                found = False
                if section in section_markers:
                    for marker in section_markers[section]:
                        if marker.lower() in text_lower:
                            found = True
                            break
                optional_found[section] = found
            
            optional_coverage = sum(optional_found.values()) / max(len(optional_sections), 1) if optional_sections else 0
            metrics['optional_sections_found'] = optional_found
            metrics['optional_coverage'] = optional_coverage
            
            # Word and sentence bounds (basic scoring)
            word_adequacy = 1.0 if word_count >= 100 else word_count / 100.0
            sentence_adequacy = 1.0 if sentence_count >= 3 else sentence_count / 3.0
            
            metrics['word_adequacy'] = word_adequacy
            metrics['sentence_adequacy'] = sentence_adequacy
            
            # Aggregate using structure_weight vs content_weight
            structure_weight = task_config['structure_weight']
            content_weight = task_config['content_weight']
            
            structure_score = (required_coverage * 0.7 + optional_coverage * 0.3)
            content_score = (word_adequacy + sentence_adequacy) / 2
            
            score = structure_score * structure_weight + content_score * content_weight
            
            metrics.update({
                'word_count': word_count,
                'sentence_count': sentence_count,
                'structure_score': structure_score,
                'content_score': content_score
            })
        
        else:
            # Fallback for unknown tasks
            score = 0.5
            metrics = {'task': task, 'fallback_scoring': True}
        
        return {
            "score": score,
            "confidence": self.config['evaluation_tiers']['structural']['base_confidence'],
            "metrics": metrics
        }