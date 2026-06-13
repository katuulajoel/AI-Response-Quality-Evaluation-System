# AI Response Quality Evaluation System

## Overview

Your company's AI-powered customer support chatbot generates thousands of responses daily, but quality is inconsistent. The team needs an automated evaluation system to assess response quality and catch issues before they reach customers.

## Problem Statement

Your AI chatbot produces varied quality responses. Some are accurate and helpful, others are incorrect or unprofessional. Manual review cannot scale to thousands of daily responses. You need automated evaluation using multiple assessment approaches to ensure consistent quality.

The evaluation system faces three challenges:

1. **Traditional Metrics Limitations**: Basic string matching misses semantic similarity and cannot judge tone, helpfulness, or appropriateness.

2. **Subjective Quality Assessment**: Quality involves multiple dimensions (accuracy, helpfulness, professionalism, clarity) that require nuanced understanding.

3. **Reliability Concerns**: Single evaluations can be biased or inconsistent. Multiple independent assessments with consensus provide robustness.

The system has 3 critical missing implementations affecting:

- No baseline similarity metrics for quick quality checks
- No nuanced LLM-based evaluation with structured output
- No multi-judge consensus to ensure reliability

## Files to Fix

- `src/similarity_metrics.py`: Implement cosine similarity, BLEU, ROUGE-L, and multi-metric evaluation
- `src/judge_evaluation.py`: Implement judge prompts, parsing, and quality classification
- `src/multi_judge_system.py`: Implement multi-judge evaluation and consensus scoring

## Success Criteria

Your implementation will be evaluated on these criteria:

- **Metric correctness**: Accurate implementation of cosine, BLEU, ROUGE-L algorithms
- **Judge quality**: Structured JSON output with scores and clear justifications
- **Consensus mechanism**: Correct weighted averaging and disagreement detection
- **Robustness**: Handles edge cases (empty strings, None, malformed JSON)
- **Test passage**: Minimum 30/38 tests passing (79% threshold)
- **Production readiness**: No crashes on invalid input, clear error messages

## Time Limit

45 minutes

## Dataset

The challenge uses a **constant dataset** located in `data/evaluation_dataset.csv`. This ensures all candidates work with identical data for fair evaluation.

**Dataset Features:**

- `response`: AI-generated response text
- `reference`: Golden reference response (ground truth)
- `query`: Original customer question
- `expected_quality`: Quality category (excellent, good, fair, poor)

**Dataset Stats:** 50+ response pairs covering various quality levels for comprehensive testing

## Three Tasks

### Task 1: `src/similarity_metrics.py` - Traditional Evaluation Metrics

**Issue:** The similarity metrics module is incomplete. There is no cosine similarity implementation for semantic comparison, no BLEU score for n-gram overlap assessment, and no ROUGE-L for content recall measurement. This prevents fast baseline quality checks.

**Why this matters:** Traditional metrics provide fast, consistent baselines for evaluation. Cosine similarity captures semantic meaning, BLEU measures word choice precision, and ROUGE focuses on content recall. Combined, they give multi-faceted quality assessment that scales to thousands of evaluations per minute.

**Requirements:**

- Implement `calculate_cosine_similarity()` using sentence embeddings
- Use sentence-transformers library with 'all-MiniLM-L6-v2' model
- Normalize embeddings before computing cosine similarity
- Implement `calculate_bleu_score()` with n-gram precision (1-4 grams) and brevity penalty
- Implement `calculate_rouge_l()` finding longest common subsequence and calculating F1
- Implement `evaluate_with_multiple_metrics()` combining metrics with weighted averaging
- All scores normalized to 0-1 range

---

### Task 2: `src/judge_evaluation.py` - LLM-as-a-Judge Evaluation

**Issue:** The LLM judge evaluation module is incomplete. There are no judge prompts with clear criteria, no JSON parsing logic, and no quality classification. This prevents nuanced quality assessment that captures appropriateness, empathy, and logical coherence.

**Why this matters:** LLM judges capture nuanced quality aspects that traditional metrics miss - empathy, appropriateness, logical coherence, and helpfulness. Structured prompts with explicit criteria ensure consistent, actionable evaluations that guide improvement.

**Requirements:**

- Implement `create_judge_prompt()` with explicit rubric and scoring scale (0-10)
- Request JSON output format for structured parsing
- Include evaluation dimensions: accuracy, helpfulness, professionalism, clarity
- Implement `parse_judge_response()` extracting scores and justifications from JSON
- Handle malformed JSON gracefully (return error dict with evaluation_failed: True)
- Implement `evaluate_response_quality()` running complete judge evaluation
- Implement `classify_response_quality()` categorizing by score (Excellent: 8-10, Good: 6-7, Fair: 4-5, Poor: 0-3)

---

### Task 3: `src/multi_judge_system.py` - Multi-Judge Consensus System

**Issue:** The multi-judge system is incomplete. There is no logic for collecting independent evaluations from multiple judges, no consensus scoring algorithm, and no disagreement detection. This prevents reliability through diversity and makes the system vulnerable to single-judge biases.

**Why this matters:** Single judges have blind spots and biases. Multi-judge systems provide reliability through diversity, catching issues individual judges miss while maintaining scalability through automated consensus. Disagreement detection identifies controversial cases needing human review.

**Requirements:**

- Implement `evaluate_with_multiple_judges()` collecting independent evaluations
- Each judge evaluates independently without shared state
- Implement `calculate_consensus_score()` using weighted averaging
- Default to equal weights if not specified
- Implement `detect_disagreement()` calculating standard deviation
- Flag cases where standard deviation > 2.0
- Implement `calculate_confidence()` based on judge agreement
- High agreement = high confidence (inverse of variance)
- Filter out failed evaluations before calculating consensus

---
