"""
Pytest configuration and shared fixtures
"""

import sys
from pathlib import Path
import pytest
from sentence_transformers import SentenceTransformer

# Add src directory to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture(scope="session")
def embedding_model():
    """
    Fixture providing SentenceTransformer model for embeddings.
    Scoped to session to avoid reloading model for each test.
    
    Returns:
        SentenceTransformer model instance
    """
    return SentenceTransformer('all-MiniLM-L6-v2')


@pytest.fixture
def sample_texts():
    """
    Fixture providing sample text pairs for testing similarity metrics.
    
    Returns:
        Dictionary with various text comparison scenarios
    """
    return {
        'identical': {
            'text1': 'The quick brown fox jumps over the lazy dog',
            'text2': 'The quick brown fox jumps over the lazy dog'
        },
        'similar': {
            'text1': 'I understand your concern about the delayed shipment.',
            'text2': 'I can see you are worried about your order being late.'
        },
        'different': {
            'text1': 'The weather is sunny today.',
            'text2': 'Programming requires logical thinking.'
        },
        'empty': {
            'text1': '',
            'text2': 'Some text here'
        },
        'none': {
            'text1': None,
            'text2': 'Some text here'
        }
    }


@pytest.fixture
def sample_evaluations():
    """
    Fixture providing sample evaluation dictionaries for multi-judge testing.
    
    Returns:
        Dictionary with various evaluation scenarios
    """
    return {
        'high_agreement': [
            {'overall_score': 8, 'evaluation_failed': False},
            {'overall_score': 8, 'evaluation_failed': False},
            {'overall_score': 9, 'evaluation_failed': False}
        ],
        'disagreement': [
            {'overall_score': 9, 'evaluation_failed': False},
            {'overall_score': 4, 'evaluation_failed': False},
            {'overall_score': 7, 'evaluation_failed': False}
        ],
        'with_failures': [
            {'overall_score': 8, 'evaluation_failed': False},
            {'evaluation_failed': True, 'error': 'Judge failed'},
            {'overall_score': 7, 'evaluation_failed': False}
        ],
        'all_failed': [
            {'evaluation_failed': True, 'error': 'Failed 1'},
            {'evaluation_failed': True, 'error': 'Failed 2'}
        ]
    }


@pytest.fixture
def mock_judge_function():
    """
    Fixture providing a mock judge function for testing.
    
    Returns:
        Callable that simulates judge evaluation
    """
    def judge(query: str, response: str) -> dict:
        """Simple mock judge that returns fixed evaluation"""
        return {
            'dimensions': {
                'accuracy': {'score': 8, 'justification': 'Good accuracy'},
                'helpfulness': {'score': 7, 'justification': 'Helpful'},
                'professionalism': {'score': 9, 'justification': 'Professional'},
                'clarity': {'score': 8, 'justification': 'Clear'}
            },
            'overall_score': 8,
            'evaluation_success': True
        }
    return judge


@pytest.fixture
def mock_llm_response():
    """
    Fixture providing mock LLM judge response text.
    
    Returns:
        String simulating LLM judge output with JSON
    """
    return """Based on my evaluation, here is my assessment:

{
    "accuracy": {"score": 8, "justification": "Information is factually correct and relevant"},
    "helpfulness": {"score": 7, "justification": "Addresses the query with actionable guidance"},
    "professionalism": {"score": 9, "justification": "Maintains professional tone throughout"},
    "clarity": {"score": 8, "justification": "Well-structured and easy to understand"},
    "overall_score": 8
}"""

