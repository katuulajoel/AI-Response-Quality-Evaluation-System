"""
Test Suite for Similarity Metrics

Tests organized by difficulty:
- Easy (4 tests): Basic functionality
- Medium (5 tests): Edge cases and validation
- Hard (3 tests): Complex scenarios and integration
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from similarity_metrics import (
    calculate_cosine_similarity,
    calculate_bleu_score,
    calculate_rouge_l,
    evaluate_with_multiple_metrics
)

# ============================================================================
# EASY TESTS (Basic Functionality)
# ============================================================================

def test_cosine_similarity_identical_texts(embedding_model, sample_texts):
    """
    Identical texts should have cosine similarity close to 1.0
    """
    texts = sample_texts['identical']
    similarity = calculate_cosine_similarity(
        texts['text1'], 
        texts['text2'], 
        embedding_model
    )
    
    assert similarity is not None, "Function should return a value"
    assert isinstance(similarity, float), "Similarity should be float"
    assert 0.99 <= similarity <= 1.0, "Identical texts should have similarity near 1.0"


def test_bleu_score_perfect_match(sample_texts):
    """
    Identical texts should have BLEU score of 1.0
    """
    texts = sample_texts['identical']
    bleu = calculate_bleu_score(texts['text1'], texts['text2'])
    
    assert bleu is not None, "Function should return a value"
    assert isinstance(bleu, float), "BLEU score should be float"
    assert 0.99 <= bleu <= 1.0, "Identical texts should have BLEU = 1.0"


def test_rouge_l_perfect_match(sample_texts):
    """
    Identical texts should have ROUGE-L score of 1.0
    """
    texts = sample_texts['identical']
    rouge = calculate_rouge_l(texts['text1'], texts['text2'])
    
    assert rouge is not None, "Function should return a value"
    assert isinstance(rouge, float), "ROUGE-L score should be float"
    assert 0.99 <= rouge <= 1.0, "Identical texts should have ROUGE-L = 1.0"


def test_evaluate_multiple_metrics_returns_all_scores(embedding_model, sample_texts):
    """
    Multi-metric evaluation should return all required score fields
    """
    texts = sample_texts['similar']
    result = evaluate_with_multiple_metrics(
        texts['text1'], 
        texts['text2'], 
        embedding_model
    )
    
    assert isinstance(result, dict), "Should return dictionary"
    assert 'cosine_similarity' in result, "Should include cosine_similarity"
    assert 'bleu_score' in result, "Should include bleu_score"
    assert 'rouge_l' in result, "Should include rouge_l"
    assert 'overall_score' in result, "Should include overall_score"

# ============================================================================
# MEDIUM TESTS (Edge Cases and Validation)
# ============================================================================

def test_cosine_similarity_empty_string(embedding_model, sample_texts):
    """
    Empty string should return 0.0
    """
    texts = sample_texts['empty']
    similarity = calculate_cosine_similarity(
        texts['text1'], 
        texts['text2'], 
        embedding_model
    )
    
    assert similarity == 0.0, "Empty string should result in similarity = 0.0"


def test_cosine_similarity_none_value(embedding_model, sample_texts):
    """
    None value should return 0.0
    """
    texts = sample_texts['none']
    similarity = calculate_cosine_similarity(
        texts['text1'], 
        texts['text2'], 
        embedding_model
    )
    
    assert similarity == 0.0, "None value should result in similarity = 0.0"


def test_bleu_score_different_texts(sample_texts):
    """
    Completely different texts should have low BLEU score
    """
    texts = sample_texts['different']
    bleu = calculate_bleu_score(texts['text1'], texts['text2'])
    
    assert bleu < 0.3, "Different texts should have low BLEU score"


def test_rouge_l_partial_overlap():
    """
    Texts with partial word overlap should have intermediate ROUGE-L
    """
    text1 = "The customer wants a refund for the product"
    text2 = "The product requires a refund process"
    
    rouge = calculate_rouge_l(text1, text2)
    
    assert 0.3 <= rouge <= 0.7, "Partial overlap should give intermediate score"


def test_evaluate_multiple_metrics_custom_weights(embedding_model):
    """
    Custom weights should be accepted and applied correctly
    """
    text1 = "Order delayed by three days"
    text2 = "Shipment delayed by three days"
    
    custom_weights = {
        'cosine_similarity': 0.5,
        'bleu_score': 0.3,
        'rouge_l': 0.2
    }
    
    result = evaluate_with_multiple_metrics(
        text1, text2, embedding_model, weights=custom_weights
    )
    
    assert 'overall_score' in result, "Should return overall_score"
    assert 0 <= result['overall_score'] <= 10, "Score should be in range 0-10"

# ============================================================================
# HARD TESTS (Complex Scenarios)
# ============================================================================

def test_bleu_score_brevity_penalty():
    """
    BLEU score should apply brevity penalty for shorter candidates
    """
    reference = "I understand your concern about the delayed shipment and will help you track it"
    candidate_short = "I will help you"
    candidate_long = "I understand your concern about the delayed shipment and will help you"
    
    bleu_short = calculate_bleu_score(reference, candidate_short)
    bleu_long = calculate_bleu_score(reference, candidate_long)
    
    assert bleu_long > bleu_short, "Brevity penalty should reduce score for short candidate"
    assert bleu_short < 0.5, "Very short candidate should have low score"


def test_multi_metric_score_combination_logic(embedding_model):
    """
    Verify that overall score is correctly calculated from individual metrics
    """
    text1 = "Thank you for contacting support"
    text2 = "Thanks for reaching out to our support team"
    
    # Get individual metrics
    result = evaluate_with_multiple_metrics(text1, text2, embedding_model)
    
    # Verify calculation with default weights (0.4, 0.3, 0.3)
    expected = (
        result['cosine_similarity'] * 0.4 +
        result['bleu_score'] * 0.3 +
        result['rouge_l'] * 0.3
    ) * 10.0
    
    assert abs(result['overall_score'] - expected) < 0.01, \
        "Overall score should be weighted combination of metrics"


def test_evaluate_multiple_metrics_invalid_weights(embedding_model):
    """
    Invalid weights (not summing to 1.0) should fall back to defaults
    """
    text1 = "Customer service response"
    text2 = "Support team reply"
    
    invalid_weights = {
        'cosine_similarity': 0.5,
        'bleu_score': 0.5,
        'rouge_l': 0.5  # Sum = 1.5, should be rejected
    }
    
    result_invalid = evaluate_with_multiple_metrics(
        text1, text2, embedding_model, weights=invalid_weights
    )
    result_default = evaluate_with_multiple_metrics(
        text1, text2, embedding_model, weights=None
    )
    
    # Should produce same result as default weights
    assert abs(result_invalid['overall_score'] - result_default['overall_score']) < 0.01, \
        "Invalid weights should fall back to default weights"

