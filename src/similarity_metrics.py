"""
Module 1: Traditional Similarity Metrics

Implements evaluation metrics that compare AI responses against golden reference
responses using cosine similarity, BLEU scores, and ROUGE-L scores.
"""

from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer


def calculate_cosine_similarity(text1: str, text2: str, model: SentenceTransformer) -> float:
    """
    Calculate cosine similarity between two texts using sentence embeddings.
    
    Converts both texts to embeddings using the provided sentence transformer model,
    then computes the cosine similarity between the embedding vectors.
    
    Args:
        text1: First text to compare
        text2: Second text to compare
        model: SentenceTransformer model for generating embeddings
        
    Returns:
        Cosine similarity score between 0 and 1 (1 = identical meaning)
        
    Edge Cases:
        - Empty strings should return 0.0
        - None values should return 0.0
    """
    # Handle edge cases
    if text1 is None or text2 is None:
        return 0.0
    if text1.strip() == "" or text2.strip() == "":
        return 0.0
    
    # Generate embeddings
    embeddings = model.encode([text1, text2])
    
    # Calculate cosine similarity
    vec1 = embeddings[0]
    vec2 = embeddings[1]
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    similarity = float(dot_product / (norm1 * norm2))
    # Clamp to valid range due to floating point precision
    return max(0.0, min(1.0, similarity))


def calculate_bleu_score(reference: str, candidate: str, max_n: int = 4) -> float:
    """
    Calculate BLEU score measuring n-gram overlap between texts.
    
    Implements the BLEU metric which calculates precision for n-grams (1 to max_n)
    and combines them with a brevity penalty. BLEU is commonly used for evaluating
    machine translation and text generation quality.
    
    Formula:
    - For each n in 1 to max_n: calculate precision of n-grams
    - Geometric mean of all precisions
    - Apply brevity penalty: BP = exp(1 - ref_len/cand_len) if cand_len < ref_len else 1.0
    - BLEU = BP * geometric_mean
    
    Args:
        reference: Reference (golden) text
        candidate: Generated text to evaluate
        max_n: Maximum n-gram size (default 4)
        
    Returns:
        BLEU score between 0 and 1 (1 = perfect match)
        
    Edge Cases:
        - Empty strings should return 0.0
        - None values should return 0.0
        - If any n-gram precision is 0, return 0.0
    """
    # Handle edge cases
    if reference is None or candidate is None:
        return 0.0
    if reference.strip() == "" or candidate.strip() == "":
        return 0.0
    
    # Tokenize
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    if len(cand_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    # Calculate n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        # Only calculate precision if we can form n-grams from candidate
        if len(cand_tokens) >= n:
            precision = _get_ngram_precision(ref_tokens, cand_tokens, n)
            precisions.append(precision)
    
    # If any precision is 0, return 0.0 (for matching n-grams that are possible)
    if any(p == 0 for p in precisions):
        return 0.0
    
    # Geometric mean of precisions
    log_precisions = [np.log(p) for p in precisions if p > 0]
    if len(log_precisions) == 0:
        return 0.0
    
    geo_mean = np.exp(np.mean(log_precisions))
    
    # Brevity penalty
    brevity_penalty = _calculate_brevity_penalty(len(ref_tokens), len(cand_tokens))
    
    return float(geo_mean * brevity_penalty)


def _get_ngram_precision(ref_tokens, cand_tokens, n):
    """Helper function to calculate n-gram precision."""
    if len(cand_tokens) < n:
        return 0.0
    
    # Get n-grams
    def get_ngrams(tokens, n):
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngrams.append(tuple(tokens[i:i + n]))
        return ngrams
    
    cand_ngrams = get_ngrams(cand_tokens, n)
    ref_ngrams = get_ngrams(ref_tokens, n)
    
    if len(cand_ngrams) == 0:
        return 0.0
    
    # Count clipped n-gram matches
    ref_ngram_counts = {}
    for ng in ref_ngrams:
        ref_ngram_counts[ng] = ref_ngram_counts.get(ng, 0) + 1
    
    matches = 0
    for ng in cand_ngrams:
        if ng in ref_ngram_counts and ref_ngram_counts[ng] > 0:
            matches += 1
            ref_ngram_counts[ng] -= 1
    
    return matches / len(cand_ngrams)


def _calculate_brevity_penalty(ref_len, cand_len):
    """Calculate brevity penalty."""
    if cand_len > ref_len:
        return 1.0
    if cand_len == 0:
        return 0.0
    return np.exp(1 - ref_len / cand_len)


def calculate_rouge_l(reference: str, candidate: str) -> float:
    """
    Calculate ROUGE-L score using longest common subsequence.
    
    ROUGE-L measures the longest common subsequence (LCS) between reference and
    candidate text, providing a recall-oriented metric that captures content overlap
    without requiring consecutive matches.
    
    Formula:
    - Find LCS length between reference and candidate
    - Precision = LCS_length / candidate_length
    - Recall = LCS_length / reference_length
    - F1 = 2 * (Precision * Recall) / (Precision + Recall)
    
    Args:
        reference: Reference (golden) text
        candidate: Generated text to evaluate
        
    Returns:
        ROUGE-L F1 score between 0 and 1 (1 = perfect match)
        
    Edge Cases:
        - Empty strings should return 0.0
        - None values should return 0.0
        - If precision + recall = 0, return 0.0
    """
    # Handle edge cases
    if reference is None or candidate is None:
        return 0.0
    if reference.strip() == "" or candidate.strip() == "":
        return 0.0
    
    # Tokenize
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    
    if len(ref_tokens) == 0 or len(cand_tokens) == 0:
        return 0.0
    
    # Calculate LCS length
    lcs_length = _lcs_length(ref_tokens, cand_tokens)
    
    if lcs_length == 0:
        return 0.0
    
    # Calculate precision and recall
    precision = lcs_length / len(cand_tokens)
    recall = lcs_length / len(ref_tokens)
    
    # Calculate F1 score
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)


def _lcs_length(seq1, seq2):
    """Calculate length of longest common subsequence using dynamic programming."""
    m, n = len(seq1), len(seq2)
    
    # Use dynamic programming
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    
    return dp[m][n]


def evaluate_with_multiple_metrics(
    reference: str,
    candidate: str,
    model: SentenceTransformer,
    weights: Dict[str, float] = None
) -> Dict[str, float]:
    """
    Evaluate response using multiple metrics with weighted combination.
    
    Combines cosine similarity, BLEU score, and ROUGE-L score to provide
    comprehensive evaluation. Returns individual metric scores and a weighted
    overall score.
    
    Default weights:
    - cosine_similarity: 0.4 (semantic meaning)
    - bleu_score: 0.3 (precision/word choice)
    - rouge_l: 0.3 (content recall)
    
    Args:
        reference: Reference (golden) text
        candidate: Generated text to evaluate
        model: SentenceTransformer model for embeddings
        weights: Optional custom weights for metrics (must sum to 1.0)
        
    Returns:
        Dictionary with:
        - 'cosine_similarity': float
        - 'bleu_score': float
        - 'rouge_l': float
        - 'overall_score': float (weighted combination, scaled 0-10)
        
    Edge Cases:
        - If weights provided, validate they sum to 1.0 (±0.01 tolerance)
        - If weights invalid, use default weights
        - Empty/None inputs should return all scores as 0.0
    """
    # Default weights
    default_weights = {
        'cosine_similarity': 0.4,
        'bleu_score': 0.3,
        'rouge_l': 0.3
    }
    
    # Validate custom weights
    if weights is not None:
        required_keys = {'cosine_similarity', 'bleu_score', 'rouge_l'}
        if set(weights.keys()) == required_keys:
            weight_sum = sum(weights.values())
            if abs(weight_sum - 1.0) <= 0.01:
                default_weights = weights
    
    # Handle edge cases for empty/None inputs
    if reference is None or candidate is None or reference.strip() == "" or candidate.strip() == "":
        return {
            'cosine_similarity': 0.0,
            'bleu_score': 0.0,
            'rouge_l': 0.0,
            'overall_score': 0.0
        }
    
    # Calculate individual metrics
    cosine_sim = calculate_cosine_similarity(reference, candidate, model)
    bleu = calculate_bleu_score(reference, candidate)
    rouge = calculate_rouge_l(reference, candidate)
    
    # Calculate weighted overall score (scaled 0-10)
    overall = (
        cosine_sim * default_weights['cosine_similarity'] +
        bleu * default_weights['bleu_score'] +
        rouge * default_weights['rouge_l']
    ) * 10.0
    
    return {
        'cosine_similarity': cosine_sim,
        'bleu_score': bleu,
        'rouge_l': rouge,
        'overall_score': overall
    }

