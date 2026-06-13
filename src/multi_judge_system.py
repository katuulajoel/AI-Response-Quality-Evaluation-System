"""
Module 3: Multi-Judge Consensus System

Implements robust evaluation framework using multiple independent judges with
consensus calculation, disagreement detection, and confidence scoring.
"""

from typing import List, Dict, Any, Callable
import numpy as np


def evaluate_with_multiple_judges(
    query: str,
    response: str,
    judge_functions: List[Callable[[str, str], Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """
    Collect independent evaluations from multiple judge functions.
    
    Each judge function should evaluate the same query-response pair independently
    without knowledge of other judges' scores. This prevents cascade failures where
    one incorrect judgment influences others.
    
    Args:
        query: Customer's original question
        response: AI-generated response to evaluate
        judge_functions: List of judge callables, each taking (query, response)
                        and returning evaluation dict with 'overall_score'
        
    Returns:
        List of evaluation dictionaries, one per judge
        
    Edge Cases:
        - If a judge function raises an error, catch it and mark that evaluation as failed
        - Continue with remaining judges even if one fails
        - Return partial results with error indication for failed judges
    """
    evaluations = []
    
    for judge_func in judge_functions:
        try:
            result = judge_func(query, response)
            # Mark as not failed
            result['evaluation_failed'] = False
            evaluations.append(result)
        except Exception as e:
            # Mark as failed with error info
            evaluations.append({
                'evaluation_failed': True,
                'error': str(type(e).__name__),
                'error_message': str(e)
            })
    
    return evaluations


def calculate_consensus_score(
    evaluations: List[Dict[str, Any]],
    weights: List[float] = None
) -> float:
    """
    Calculate consensus score using weighted averaging of judge scores.
    
    Combines multiple judges' overall scores using weighted averaging. Default
    weights are equal for all judges, but custom weights can prioritize certain
    judges based on their historical accuracy.
    
    Formula:
    consensus = sum(score_i * weight_i) / sum(weight_i)
    
    Args:
        evaluations: List of evaluation dictionaries with 'overall_score'
        weights: Optional list of weights (same length as evaluations)
                Default: equal weights for all judges
        
    Returns:
        Weighted average consensus score (0-10 scale)
        
    Edge Cases:
        - Filter out failed evaluations (those without 'overall_score')
        - If all evaluations failed, return 0.0
        - If weights provided but wrong length, use equal weights
        - If weights don't sum to positive value, use equal weights
        - Weights should be normalized (sum to 1.0) before calculation
    """
    # Filter out failed evaluations
    valid_evaluations = [
        e for e in evaluations 
        if not e.get('evaluation_failed', False) and 'overall_score' in e
    ]
    
    if len(valid_evaluations) == 0:
        return 0.0
    
    # Handle weights
    n = len(valid_evaluations)
    if weights is None or len(weights) != len(evaluations) or sum(weights) <= 0:
        # Use equal weights
        weights = [1.0 / n] * n
    else:
        # Normalize weights to sum to 1.0
        weights = [w / sum(weights) for w in weights]
    
    # Map weights to valid evaluations only
    # If evaluations have same length, use weights directly for valid ones
    if len(weights) == len(valid_evaluations):
        valid_weights = weights
    else:
        valid_weights = [1.0 / n] * n
    
    # Calculate weighted average
    weighted_sum = sum(
        e['overall_score'] * w 
        for e, w in zip(valid_evaluations, valid_weights)
    )
    
    return float(weighted_sum)


def detect_disagreement(
    evaluations: List[Dict[str, Any]],
    threshold: float = 2.0
) -> bool:
    """
    Detect significant disagreement between judges.
    
    Calculates standard deviation of overall scores. High standard deviation
    indicates judges fundamentally disagree on quality, suggesting the case
    may require human review.
    
    Typical thresholds:
    - < 1.5: Strong agreement
    - 1.5-2.5: Moderate disagreement
    - > 2.5: Significant disagreement
    
    Args:
        evaluations: List of evaluation dictionaries with 'overall_score'
        threshold: Standard deviation threshold for flagging disagreement
        
    Returns:
        True if standard deviation >= threshold, False otherwise
        
    Edge Cases:
        - Filter out failed evaluations before calculating
        - If fewer than 2 valid evaluations, return False
        - If all scores are identical, std_dev = 0 (no disagreement)
    """
    # Filter out failed evaluations
    valid_scores = [
        e['overall_score'] for e in evaluations
        if not e.get('evaluation_failed', False) and 'overall_score' in e
    ]
    
    # Need at least 2 scores to calculate standard deviation
    if len(valid_scores) < 2:
        return False
    
    # Calculate standard deviation
    if all(s == valid_scores[0] for s in valid_scores):
        return False  # All identical, no disagreement
    
    std_dev = np.std(valid_scores, ddof=0)  # Population std dev
    
    return std_dev >= threshold


def calculate_confidence(evaluations: List[Dict[str, Any]]) -> float:
    """
    Calculate evaluation confidence based on judge agreement.
    
    High agreement (low variance) indicates high confidence in the evaluation.
    Converts standard deviation to confidence score where lower variance means
    higher confidence.
    
    Formula:
    confidence = 1.0 / (1.0 + std_dev)
    
    This gives:
    - std_dev = 0 (perfect agreement) -> confidence = 1.0
    - std_dev = 1.0 -> confidence = 0.5
    - std_dev = 4.0 -> confidence = 0.2
    
    Args:
        evaluations: List of evaluation dictionaries with 'overall_score'
        
    Returns:
        Confidence score between 0 and 1 (1 = highest confidence)
        
    Edge Cases:
        - Filter out failed evaluations before calculating
        - If fewer than 2 valid evaluations, return 0.0
        - If all scores identical (std_dev = 0), return 1.0
    """
    # Filter out failed evaluations
    valid_scores = [
        e['overall_score'] for e in evaluations
        if not e.get('evaluation_failed', False) and 'overall_score' in e
    ]
    
    # Need at least 2 scores
    if len(valid_scores) < 2:
        return 0.0
    
    # Check for perfect agreement
    if all(s == valid_scores[0] for s in valid_scores):
        return 1.0
    
    # Calculate standard deviation
    std_dev = np.std(valid_scores, ddof=0)  # Population std dev
    
    # Calculate confidence
    confidence = 1.0 / (1.0 + std_dev)
    
    return float(confidence)

