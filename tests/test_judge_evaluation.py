"""
Test Suite for Judge Evaluation

Tests organized by difficulty:
- Easy (3 tests): Basic functionality
- Medium (5 tests): Parsing and validation
- Hard (3 tests): Error handling and integration
"""

import sys
from pathlib import Path
import pytest
import json

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from judge_evaluation import (
    create_judge_prompt,
    parse_judge_response,
    evaluate_response_quality,
    classify_response_quality
)

# ============================================================================
# EASY TESTS (Basic Functionality)
# ============================================================================

def test_create_judge_prompt_includes_query_and_response():
    """
    Judge prompt should include both query and response
    """
    query = "How do I reset my password?"
    response = "You can reset your password by clicking the forgot password link."
    
    prompt = create_judge_prompt(query, response)
    
    assert prompt is not None, "Prompt should be created"
    assert isinstance(prompt, str), "Prompt should be string"
    assert query in prompt, "Prompt should contain the query"
    assert response in prompt, "Prompt should contain the response"


def test_create_judge_prompt_includes_evaluation_criteria():
    """
    Judge prompt should include evaluation criteria
    """
    query = "Test query"
    response = "Test response"
    
    prompt = create_judge_prompt(query, response)
    
    # Check for key evaluation dimensions
    assert "accuracy" in prompt.lower(), "Should include accuracy criterion"
    assert "helpfulness" in prompt.lower(), "Should include helpfulness criterion"
    assert "professionalism" in prompt.lower(), "Should include professionalism criterion"
    assert "clarity" in prompt.lower(), "Should include clarity criterion"


def test_classify_quality_excellent():
    """
    Score >= 9 should be classified as excellent
    """
    evaluation = {'overall_score': 9}
    classification = classify_response_quality(evaluation)
    
    assert classification == "excellent", "Score of 9 should be excellent"


# ============================================================================
# MEDIUM TESTS (Parsing and Validation)
# ============================================================================

def test_parse_judge_response_valid_json(mock_llm_response):
    """
    Valid JSON response should be parsed correctly
    """
    parsed = parse_judge_response(mock_llm_response)
    
    assert isinstance(parsed, dict), "Should return dictionary"
    assert 'accuracy' in parsed, "Should extract accuracy"
    assert 'helpfulness' in parsed, "Should extract helpfulness"
    assert 'professionalism' in parsed, "Should extract professionalism"
    assert 'clarity' in parsed, "Should extract clarity"
    assert 'overall_score' in parsed, "Should extract overall_score"


def test_parse_judge_response_score_validation():
    """
    Scores should be validated to be in range 1-10
    """
    response_with_invalid_score = """{
        "accuracy": {"score": 15, "justification": "Test"},
        "helpfulness": {"score": -2, "justification": "Test"},
        "professionalism": {"score": 8, "justification": "Test"},
        "clarity": {"score": 7, "justification": "Test"},
        "overall_score": 8
    }"""
    
    parsed = parse_judge_response(response_with_invalid_score)
    
    # Invalid scores should be set to 5
    assert parsed['accuracy']['score'] == 5, "Out of range score should be set to 5"
    assert parsed['helpfulness']['score'] == 5, "Negative score should be set to 5"


def test_parse_judge_response_missing_fields():
    """
    Missing fields should be handled gracefully with defaults
    """
    incomplete_response = """{
        "accuracy": {"score": 8, "justification": "Good"},
        "clarity": {"score": 7, "justification": "Clear"}
    }"""
    
    parsed = parse_judge_response(incomplete_response)
    
    assert 'helpfulness' in parsed, "Missing field should be filled with default"
    assert 'professionalism' in parsed, "Missing field should be filled with default"
    assert parsed.get('error', False), "Should flag error for missing fields"


def test_classify_quality_all_categories():
    """
    Test all quality classification categories
    """
    assert classify_response_quality({'overall_score': 10}) == "excellent"
    assert classify_response_quality({'overall_score': 9}) == "excellent"
    assert classify_response_quality({'overall_score': 8}) == "good"
    assert classify_response_quality({'overall_score': 7}) == "good"
    assert classify_response_quality({'overall_score': 6}) == "fair"
    assert classify_response_quality({'overall_score': 5}) == "fair"
    assert classify_response_quality({'overall_score': 4}) == "poor"
    assert classify_response_quality({'overall_score': 1}) == "poor"


def test_classify_quality_edge_cases():
    """
    Edge cases should return 'unknown'
    """
    assert classify_response_quality({}) == "unknown"
    assert classify_response_quality({'overall_score': None}) == "unknown"
    assert classify_response_quality(None) == "unknown"

# ============================================================================
# HARD TESTS (Error Handling and Integration)
# ============================================================================

def test_parse_judge_response_malformed_json():
    """
    Malformed JSON should be handled gracefully
    """
    malformed = "This is not JSON at all {incomplete"
    
    parsed = parse_judge_response(malformed)
    
    assert isinstance(parsed, dict), "Should return dict even with malformed JSON"
    assert parsed.get('error', False), "Should flag error"
    assert 'message' in parsed, "Should include error message"


def test_parse_judge_response_json_with_text():
    """
    JSON embedded in text should be extracted correctly
    """
    response_with_text = """Here is my evaluation of the response:

{
    "accuracy": {"score": 8, "justification": "Correct information"},
    "helpfulness": {"score": 7, "justification": "Addresses the issue"},
    "professionalism": {"score": 9, "justification": "Very professional"},
    "clarity": {"score": 8, "justification": "Well structured"},
    "overall_score": 8
}

I hope this helps!"""
    
    parsed = parse_judge_response(response_with_text)
    
    assert 'accuracy' in parsed, "Should extract JSON despite surrounding text"
    assert parsed['accuracy']['score'] == 8, "Should parse scores correctly"
    assert parsed['overall_score'] == 8, "Should parse overall score"


def test_evaluate_response_quality_complete_flow():
    """
    Test complete evaluation flow with mock judge function
    """
    query = "My order hasn't arrived yet. Can you help?"
    response = "I apologize for the delay. Let me check your order status right away."
    
    def mock_judge(prompt):
        """Mock judge that returns valid JSON"""
        return """{
            "accuracy": {"score": 9, "justification": "Appropriate response"},
            "helpfulness": {"score": 8, "justification": "Offers to help"},
            "professionalism": {"score": 10, "justification": "Very professional"},
            "clarity": {"score": 9, "justification": "Clear message"},
            "overall_score": 9
        }"""
    
    result = evaluate_response_quality(query, response, mock_judge)
    
    assert result['evaluation_success'], "Evaluation should succeed"
    assert 'dimensions' in result, "Should include dimensions"
    assert 'overall_score' in result, "Should include overall score"
    assert result['overall_score'] == 9, "Should parse overall score correctly"
    assert len(result['dimensions']) == 4, "Should include all 4 dimensions"

