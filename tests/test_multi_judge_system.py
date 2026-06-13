"""
Test Suite for Multi-Judge System

Tests organized by difficulty:
- Easy (3 tests): Basic functionality
- Medium (5 tests): Consensus and disagreement
- Hard (4 tests): Complex scenarios and error handling
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from multi_judge_system import (
    evaluate_with_multiple_judges,
    calculate_consensus_score,
    detect_disagreement,
    calculate_confidence
)

# ============================================================================
# EASY TESTS (Basic Functionality)
# ============================================================================

def test_evaluate_with_multiple_judges_returns_list():
    """
    Should return list of evaluations from multiple judges
    """
    query = "Test query"
    response = "Test response"
    
    def judge1(q, r):
        return {'overall_score': 8}
    
    def judge2(q, r):
        return {'overall_score': 7}
    
    judges = [judge1, judge2]
    results = evaluate_with_multiple_judges(query, response, judges)
    
    assert isinstance(results, list), "Should return list"
    assert len(results) == 2, "Should have 2 results"
    assert all('overall_score' in r or 'evaluation_failed' in r for r in results), \
        "Each result should have overall_score or failure flag"


def test_calculate_consensus_score_basic():
    """
    Should calculate average consensus from evaluations
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False},
        {'overall_score': 9, 'evaluation_failed': False},
        {'overall_score': 7, 'evaluation_failed': False}
    ]
    
    consensus = calculate_consensus_score(evaluations)
    
    assert consensus is not None, "Should return a score"
    assert isinstance(consensus, float), "Should return float"
    assert 7.0 <= consensus <= 9.0, "Should be average of scores (7-9)"


def test_detect_disagreement_basic():
    """
    Should return boolean indicating disagreement status
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False},
        {'overall_score': 8, 'evaluation_failed': False}
    ]
    
    disagreement = detect_disagreement(evaluations)
    
    assert isinstance(disagreement, bool), "Should return boolean"
    assert not disagreement, "Identical scores should not show disagreement"

# ============================================================================
# MEDIUM TESTS (Consensus and Disagreement)
# ============================================================================

def test_calculate_consensus_with_equal_weights(sample_evaluations):
    """
    Consensus with no weights should use equal weighting
    """
    evaluations = sample_evaluations['high_agreement']
    
    consensus = calculate_consensus_score(evaluations)
    
    # Manual calculation: (8 + 8 + 9) / 3 = 8.333...
    expected = (8 + 8 + 9) / 3
    assert abs(consensus - expected) < 0.01, "Should calculate simple average"


def test_calculate_consensus_with_custom_weights(sample_evaluations):
    """
    Consensus should respect custom weights
    """
    evaluations = sample_evaluations['high_agreement']
    weights = [0.5, 0.3, 0.2]  # Weight first judge more heavily
    
    consensus = calculate_consensus_score(evaluations, weights)
    
    # Manual calculation: 8*0.5 + 8*0.3 + 9*0.2 = 8.2
    expected = 8 * 0.5 + 8 * 0.3 + 9 * 0.2
    assert abs(consensus - expected) < 0.01, "Should apply custom weights"


def test_detect_disagreement_high_variance(sample_evaluations):
    """
    Large score differences should trigger disagreement flag
    """
    evaluations = sample_evaluations['disagreement']
    
    disagreement = detect_disagreement(evaluations, threshold=2.0)
    
    assert disagreement, "Large score variance should flag disagreement"


def test_calculate_confidence_high_agreement(sample_evaluations):
    """
    High agreement should yield high confidence
    """
    evaluations = sample_evaluations['high_agreement']
    
    confidence = calculate_confidence(evaluations)
    
    assert 0.0 <= confidence <= 1.0, "Confidence should be in range [0, 1]"
    assert confidence > 0.65, "High agreement should yield high confidence"


def test_calculate_confidence_disagreement(sample_evaluations):
    """
    High disagreement should yield low confidence
    """
    evaluations = sample_evaluations['disagreement']
    
    confidence = calculate_confidence(evaluations)
    
    assert 0.0 <= confidence <= 1.0, "Confidence should be in range [0, 1]"
    assert confidence < 0.5, "High disagreement should yield low confidence"

# ============================================================================
# HARD TESTS (Complex Scenarios and Error Handling)
# ============================================================================

def test_evaluate_with_multiple_judges_handles_errors():
    """
    Should handle judge function errors gracefully
    """
    query = "Test query"
    response = "Test response"
    
    def good_judge(q, r):
        return {'overall_score': 8}
    
    def bad_judge(q, r):
        raise ValueError("Judge failed!")
    
    judges = [good_judge, bad_judge, good_judge]
    results = evaluate_with_multiple_judges(query, response, judges)
    
    assert len(results) == 3, "Should return results for all judges"
    
    # Check that failed judge is marked
    failed_count = sum(1 for r in results if r.get('evaluation_failed', False))
    assert failed_count == 1, "Should mark exactly one judge as failed"
    
    # Check that other judges succeeded
    successful = [r for r in results if not r.get('evaluation_failed', False)]
    assert len(successful) == 2, "Two judges should have succeeded"


def test_calculate_consensus_filters_failed_evaluations(sample_evaluations):
    """
    Consensus should exclude failed evaluations
    """
    evaluations = sample_evaluations['with_failures']
    
    consensus = calculate_consensus_score(evaluations)
    
    # Only scores 8 and 7 should be averaged (failed evaluation excluded)
    expected = (8 + 7) / 2
    assert abs(consensus - expected) < 0.01, "Should exclude failed evaluations"


def test_calculate_consensus_all_failed(sample_evaluations):
    """
    If all evaluations failed, should return 0.0
    """
    evaluations = sample_evaluations['all_failed']
    
    consensus = calculate_consensus_score(evaluations)
    
    assert consensus == 0.0, "All failed evaluations should yield 0.0"


def test_detect_disagreement_insufficient_data():
    """
    Should return False if fewer than 2 valid evaluations
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False}
    ]
    
    disagreement = detect_disagreement(evaluations)
    
    assert not disagreement, "Single evaluation should not flag disagreement"


def test_calculate_confidence_perfect_agreement():
    """
    Perfect agreement (std_dev = 0) should yield confidence = 1.0
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False},
        {'overall_score': 8, 'evaluation_failed': False},
        {'overall_score': 8, 'evaluation_failed': False}
    ]
    
    confidence = calculate_confidence(evaluations)
    
    assert confidence == 1.0, "Perfect agreement should yield confidence = 1.0"


def test_calculate_confidence_insufficient_data():
    """
    Fewer than 2 valid evaluations should return 0.0
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False}
    ]
    
    confidence = calculate_confidence(evaluations)
    
    assert confidence == 0.0, "Single evaluation should yield confidence = 0.0"


def test_consensus_with_mismatched_weights():
    """
    Mismatched weight count should fall back to equal weights
    """
    evaluations = [
        {'overall_score': 8, 'evaluation_failed': False},
        {'overall_score': 6, 'evaluation_failed': False},
        {'overall_score': 9, 'evaluation_failed': False}
    ]
    
    # Wrong number of weights
    wrong_weights = [0.5, 0.5]  # Only 2 weights for 3 evaluations
    
    consensus = calculate_consensus_score(evaluations, wrong_weights)
    
    # Should use equal weights: (8 + 6 + 9) / 3
    expected = (8 + 6 + 9) / 3
    assert abs(consensus - expected) < 0.01, "Should fall back to equal weights"

