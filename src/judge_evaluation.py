"""
Module 2: LLM-as-a-Judge Evaluation

Implements LLM-based evaluation system that provides nuanced quality assessment
with structured output, multi-dimensional scoring, and quality classification.
"""

from typing import Dict, Any, Optional
import json
import re


def create_judge_prompt(query: str, response: str) -> str:
    """
    Create a structured judge prompt with clear evaluation criteria and rubrics.
    
    The prompt should instruct an LLM to evaluate a customer service response across
    multiple dimensions: accuracy, helpfulness, professionalism, and clarity.
    
    Prompt should include:
    - Clear role definition for the judge
    - The customer query and AI response to evaluate
    - Specific evaluation criteria with 1-10 scoring scales
    - Rubric examples showing what constitutes high vs low scores
    - Request for JSON output format
    
    Expected JSON format:
    {
        "accuracy": {"score": 1-10, "justification": "..."},
        "helpfulness": {"score": 1-10, "justification": "..."},
        "professionalism": {"score": 1-10, "justification": "..."},
        "clarity": {"score": 1-10, "justification": "..."},
        "overall_score": 1-10
    }
    
    Args:
        query: The customer's original question/request
        response: The AI-generated response to evaluate
        
    Returns:
        Formatted judge prompt string
    """
    prompt = f"""You are an expert evaluator of customer service responses. Your task is to evaluate the quality of an AI-generated response to a customer query.

## Customer Query:
{query}

## AI Response to Evaluate:
{response}

## Evaluation Criteria:

Evaluate the response across the following dimensions (score 1-10 for each):

### 1. Accuracy (1-10)
- Score 9-10: Factually correct, complete information that directly addresses the query
- Score 5-6: Mostly correct but missing some details or minor inaccuracies
- Score 1-2: Significant factual errors or misleading information

### 2. Helpfulness (1-10)
- Score 9-10: Provides actionable, comprehensive solution that fully addresses customer need
- Score 5-6: Addresses the query but could be more thorough or actionable
- Score 1-2: Unhelpful response that doesn't address the customer's concern

### 3. Professionalism (1-10)
- Score 9-10: Consistently professional tone, appropriate empathy, respectful language
- Score 5-6: Generally professional with minor tone issues
- Score 1-2: Unprofessional tone, lacks empathy, or inappropriate language

### 4. Clarity (1-10)
- Score 9-10: Exceptionally clear, well-structured, easy to understand
- Score 5-6: Generally clear but could be better organized or more concise
- Score 1-2: Confusing, poorly structured, or difficult to follow

## Overall Score (1-10)
Provide an overall quality score representing the general quality of the response.

## Output Format:
Return your evaluation in the following JSON format:
{{
    "accuracy": {{"score": 8, "justification": "Information is accurate and relevant"}},
    "helpfulness": {{"score": 7, "justification": "Provides helpful guidance but could be more detailed"}},
    "professionalism": {{"score": 9, "justification": "Maintains professional tone throughout"}},
    "clarity": {{"score": 8, "justification": "Well-structured and easy to understand"}},
    "overall_score": 8
}}"""
    
    return prompt


def parse_judge_response(judge_output: str) -> Dict[str, Any]:
    """
    Parse structured output from LLM judge into dictionary format.
    
    Extracts JSON from the judge's response, handling cases where the judge
    includes additional text before/after the JSON structure. Uses regex to
    find JSON blocks and parses them.
    
    Expected structure:
    {
        "accuracy": {"score": int, "justification": str},
        "helpfulness": {"score": int, "justification": str},
        "professionalism": {"score": int, "justification": str},
        "clarity": {"score": int, "justification": str},
        "overall_score": int
    }
    
    Args:
        judge_output: Raw text output from LLM judge
        
    Returns:
        Parsed dictionary with evaluation data
        
    Edge Cases:
        - If no JSON found, return empty dict with error flag
        - If JSON is malformed, return empty dict with error flag
        - If required fields missing, return partial data with error flag
        - Validate score ranges (1-10), set to 5 if out of range
    """
    if judge_output is None:
        return {'error': True, 'message': 'No output provided'}
    
    # Try to extract JSON using regex
    json_match = re.search(r'\{.*\}', judge_output, re.DOTALL)
    
    if not json_match:
        return {'error': True, 'message': 'No JSON found in response'}
    
    try:
        # Parse JSON
        json_str = json_match.group(0)
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        return {'error': True, 'message': f'JSON parsing error: {str(e)}'}
    
    result = {}
    has_error = False
    
    # Process dimensions
    dimensions = ['accuracy', 'helpfulness', 'professionalism', 'clarity']
    
    for dim in dimensions:
        if dim in data and isinstance(data[dim], dict):
            score = data[dim].get('score', 5)
            justification = data[dim].get('justification', '')
            
            # Validate score range (1-10), set to 5 if out of range
            if not isinstance(score, (int, float)) or score < 1 or score > 10:
                score = 5
                has_error = True
            
            result[dim] = {
                'score': int(score),
                'justification': str(justification)
            }
        else:
            # Missing dimension - fill with default
            result[dim] = {'score': 5, 'justification': ''}
            has_error = True
    
    # Process overall_score
    if 'overall_score' in data:
        overall = data['overall_score']
        if not isinstance(overall, (int, float)) or overall < 1 or overall > 10:
            overall = 5
            has_error = True
        result['overall_score'] = int(overall)
    else:
        result['overall_score'] = 5
        has_error = True
    
    # Add error flag if there were issues
    if has_error:
        result['error'] = True
        result['message'] = 'Some fields were missing or had invalid values'
    
    return result


def evaluate_response_quality(
    query: str,
    response: str,
    judge_model_func: Any
) -> Dict[str, Any]:
    """
    Run complete LLM judge evaluation on a response.
    
    Orchestrates the full evaluation process:
    1. Create judge prompt with criteria
    2. Call judge model to get evaluation
    3. Parse structured output
    4. Return formatted results
    
    Args:
        query: Customer's original question
        response: AI-generated response to evaluate
        judge_model_func: Callable that takes prompt and returns judge response
                         Should be: func(prompt: str) -> str
        
    Returns:
        Dictionary with:
        - 'dimensions': Dict of dimension scores and justifications
        - 'overall_score': Overall quality score (1-10)
        - 'evaluation_success': Boolean indicating if evaluation completed
        
    Edge Cases:
        - Handle judge model errors gracefully
        - If parsing fails, return error indication
        - Ensure all scores are in valid range (1-10)
    """
    try:
        # Step 1: Create judge prompt
        prompt = create_judge_prompt(query, response)
        
        # Step 2: Call judge model
        judge_output = judge_model_func(prompt)
        
        # Step 3: Parse the response
        parsed = parse_judge_response(judge_output)
        
        # Step 4: Format results
        dimensions = {}
        for dim in ['accuracy', 'helpfulness', 'professionalism', 'clarity']:
            if dim in parsed:
                dimensions[dim] = parsed[dim]
        
        # Check for parsing errors
        evaluation_success = not parsed.get('error', False)
        
        result = {
            'dimensions': dimensions,
            'overall_score': parsed.get('overall_score', 5),
            'evaluation_success': evaluation_success
        }
        
        # Include error info if present
        if 'message' in parsed and not evaluation_success:
            result['error_message'] = parsed['message']
        
        return result
        
    except Exception as e:
        # Handle any errors gracefully
        return {
            'dimensions': {},
            'overall_score': 0,
            'evaluation_success': False,
            'error_message': str(e)
        }


def classify_response_quality(evaluation: Dict[str, Any]) -> str:
    """
    Classify response quality based on overall score.
    
    Categories:
    - "excellent": overall_score >= 9
    - "good": overall_score >= 7
    - "fair": overall_score >= 5
    - "poor": overall_score < 5
    
    Args:
        evaluation: Evaluation dictionary from evaluate_response_quality()
        
    Returns:
        Quality classification string
        
    Edge Cases:
        - If evaluation missing overall_score, return "unknown"
        - If overall_score is None or invalid, return "unknown"
    """
    # Handle None or invalid evaluation
    if evaluation is None:
        return "unknown"
    
    # Check for overall_score
    if not isinstance(evaluation, dict) or 'overall_score' not in evaluation:
        return "unknown"
    
    score = evaluation['overall_score']
    
    # Handle None or non-numeric score
    if score is None or not isinstance(score, (int, float)):
        return "unknown"
    
    # Classify based on score
    if score >= 9:
        return "excellent"
    elif score >= 7:
        return "good"
    elif score >= 5:
        return "fair"
    else:
        return "poor"

