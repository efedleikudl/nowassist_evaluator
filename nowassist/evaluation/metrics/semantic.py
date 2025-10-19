"""Semantic similarity metrics using BERTScore and TF-IDF"""

from typing import Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from bert_score import score as bert_score


class SemanticMetrics:
    """Handles semantic similarity computation"""
    
    def __init__(self, config: Dict, stop_words: set, device: str):
        self.config = config
        self.stop_words = stop_words
        self.device = device
    
    def compute_semantic_similarity(self, text1: str, text2: str, lang: str = "de") -> Dict[str, Any]:
        """Compute semantic similarity with confidence quantification"""
        if not text1 or not text2:
            return {
                "score": 0.0, 
                "confidence": 0.0, 
                "primary_method": "none",
                "methods": {},
                "confidence_factors": ["empty_input"]
            }
        
        methods = {}
        confidence_factors = []
        
        # Primary method: BERTScore with GPU acceleration
        try:
            P, R, F1 = bert_score([text1], [text2], lang=lang, verbose=False, device=self.device)
            bertscore_val = float(F1[0])
            methods["bertscore"] = bertscore_val
        except Exception as e:
            methods["bertscore"] = 0.0
            confidence_factors.append(f"bertscore_error")
        
        # Backup method: TF-IDF cosine similarity
        try:
            vectorizer = TfidfVectorizer(
                stop_words=list(self.stop_words) if self.stop_words else None,
                max_features=1000,
                ngram_range=(1, 2)
            )
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            if tfidf_matrix.shape[0] >= 2:
                cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
                methods["tfidf_cosine"] = cosine_sim
            else:
                methods["tfidf_cosine"] = 0.0
        except Exception as e:
            methods["tfidf_cosine"] = 0.0
            confidence_factors.append("tfidf_error")
        
        # Determine primary score and confidence
        if methods.get("bertscore", 0) > 0:
            primary_score = methods["bertscore"]
            primary_method = "bertscore"
            
            # Confidence based on method agreement
            base_confidence = self.config['evaluation_tiers']['semantic']['base_confidence']
            if methods.get("tfidf_cosine", 0) > 0:
                agreement = 1.0 - abs(methods["bertscore"] - methods["tfidf_cosine"])
                confidence = base_confidence * max(0.4, agreement)  # Floor at 40%
            else:
                confidence = base_confidence * 0.8  # Reduce confidence without backup
        else:
            # Fallback to TF-IDF
            primary_score = methods.get("tfidf_cosine", 0.0)
            primary_method = "tfidf_fallback"
            confidence = 0.5
            confidence_factors.append("fallback_method")
        
        # Apply minimum confidence threshold
        min_confidence = self.config['confidence_calculation']['minimum_confidence']
        confidence = max(min_confidence, confidence)
        
        return {
            "score": primary_score,
            "confidence": confidence,
            "primary_method": primary_method,
            "methods": methods,
            "confidence_factors": confidence_factors
        }