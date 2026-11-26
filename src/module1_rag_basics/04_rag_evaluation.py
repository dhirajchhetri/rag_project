"""
Course 2, Module 1 Demo: Evaluating RAG Responses
Video: C2M1_05 - Evaluating RAG Responses

Demonstrates:
- Setting up RAGAS evaluation with standardized metrics
- Running faithfulness, relevancy, precision, and recall checks
- Building a custom LLM-as-judge evaluator
- Creating a reusable RAGTestSuite for regression testing

Requirements: ragas, datasets, langchain-openai, openai, python-dotenv

NOTE: RAGAS v0.2+ uses these column names in evaluation datasets:
  - user_input (not "question")
  - retrieved_contexts (not "contexts")
  - response (not "answer")
  - reference (not "ground_truth")
"""

import json
import logging
import warnings
from dotenv import load_dotenv

# Suppress RAGAS deprecation warnings and internal logging for cleaner demo output
warnings.filterwarnings("ignore", message=".*deprecated.*ragas.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Importing.*from 'ragas.metrics'.*", category=DeprecationWarning)
logging.getLogger("ragas").setLevel(logging.ERROR)

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

load_dotenv()

# NOTE: lines ~43-50 were not visible in the clips; `client` is used below.
client = OpenAI()


# =============================================================================
# SECTION 1: Prepare Evaluation Data
# =============================================================================

def prepare_evaluation_data(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> Dataset:
    """Prepare a HuggingFace Dataset for RAGAS evaluation.

    Maps inputs to RAGAS v0.2+ column names:
      questions     -> user_input
      answers       -> response
      contexts      -> retrieved_contexts
      ground_truths -> reference
    """
    return Dataset.from_dict({
        "user_input": questions,
        "response": answers,
        "retrieved_contexts": contexts,
        "reference": ground_truths,
    })


# =============================================================================
# SECTION 2: Run RAGAS Evaluation
# =============================================================================

def evaluate_rag_system(eval_dataset: Dataset) -> dict:
    """Run RAGAS evaluation on a prepared dataset.

    Metrics:
      - faithfulness:      Is the answer supported by the retrieved context?
      - answer_relevancy:  Does the answer address the question?
      - context_precision: Are the retrieved documents relevant?
      - context_recall:    Did we retrieve all the needed information?

    Returns a dict of metric_name -> score (0-1).
    """
    # answer_relevancy requires an embeddings model for similarity scoring
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    results = evaluate(
        dataset=eval_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        embeddings=embeddings,
    )

    # RAGAS v0.4+ returns EvaluationResult with .scores (list of per-row dicts)
    # Aggregate across all rows for a summary
    score_keys = results.scores[0].keys()
    aggregated = {}
    for key in score_keys:
        values = [row[key] for row in results.scores if row[key] is not None]
        aggregated[key] = sum(values) / len(values) if values else 0.0

    return aggregated


# =============================================================================
# SECTION 3: Custom LLM-as-Judge Evaluation
# =============================================================================

def evaluate_response_quality(
    question: str,
    answer: str,
    context: str,
) -> dict:
    """Custom evaluation using an LLM as judge.

    Scores a single RAG response on three dimensions (1-5 each):
      - accuracy:     Is the answer factually correct based on context?
      - completeness: Does it fully answer the question?
      - clarity:      Is it well-written and easy to understand?

    Returns parsed JSON with scores and reasoning.
    """
    evaluation_prompt = f"""Evaluate this RAG response on a scale of 1-5.

Question: {question}
Context Provided: {context}
Answer Given: {answer}

Rate on:
1. Accuracy (1-5): Is the answer factually correct based on context?
2. Completeness (1-5): Does it fully answer the question?
3. Clarity (1-5): Is it well-written and easy to understand?

Return JSON only: {{"accuracy": X, "completeness": X, "clarity": X, "reasoning": "..."}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-5-nano",  # cheapest; gpt-5 models only allow default temperature
            messages=[{"role": "user", "content": evaluation_prompt}],
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"Evaluation error: {e}")
        return {"accuracy": 0, "completeness": 0, "clarity": 0, "reasoning": str(e)}


# =============================================================================
# SECTION 4: RAGTestSuite - Systematic Regression Testing
# =============================================================================

class RAGTestSuite:
    """A reusable test suite for validating RAG chain outputs."""

    def __init__(self, rag_chain):
        self.chain = rag_chain
        self.test_cases: list[dict] = []

    def add_test(
        self,
        question: str,
        expected_keywords: list[str],
        expected_source: str | None = None,
    ) -> None:
        """Add a test case with a question and expected keywords."""
        self.test_cases.append({
            "question": question,
            "expected_keywords": expected_keywords,
            "expected_source": expected_source,
        })

    def run_tests(self) -> list[dict]:
        """Execute all test cases and report pass/fail for each."""
        results = []
        for test in self.test_cases:
            try:
                response = self.chain.invoke(test["question"])
                # Handle both string and AIMessage responses
                text = response if isinstance(response, str) else response.content

                keywords_found = all(
                    kw.lower() in text.lower()
                    for kw in test["expected_keywords"]
                )

                results.append({
                    "question": test["question"],
                    "passed": keywords_found,
                    "response": text[:200],
                })
            except Exception as e:
                results.append({
                    "question": test["question"],
                    "passed": False,
                    "response": f"Error: {e}",
                })

        return results


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("RAG EVALUATION DEMO - TechGear Shop")
    print("=" * 60)

    # --- Part 1: Prepare evaluation data ---
    print("\n--- Part 1: Preparing Evaluation Dataset ---")

    eval_dataset = prepare_evaluation_data(
        questions=[
            "What's the best noise-canceling headphone?",
            "Which laptop is best for software development?",
            "What's the cheapest headphone option?",
        ],
        answers=[
            "The Sony WH-1000XM5 offers industry-leading noise cancellation "
            "with 30-hour battery life and adaptive ANC.",
            "The MacBook Pro 16-inch with M3 Max chip is ideal for software "
            "development, offering powerful performance and a large display.",
            "The Samsung Galaxy Buds 2 Pro at $179.99 are the most affordable "
            "option in our headphone lineup.",
        ],
        contexts=[
            [
                "Sony WH-1000XM5 - Premium wireless headphones with "
                "industry-leading noise cancellation. Features: 30-hour "
                "battery life, Adaptive noise cancellation."
            ],
            [
                "MacBook Pro 16-inch - Professional laptop with M3 Max chip. "
                "Features: 36GB unified memory, 22-hour battery life."
            ],
            [
                "Samsung Galaxy Buds 2 Pro - True wireless earbuds with "
                "360 audio. Price: $179.99"
            ],
        ],
        ground_truths=[
            "Sony WH-1000XM5 has the best noise cancellation.",
            "MacBook Pro 16-inch with M3 Max is best for development.",
            "Samsung Galaxy Buds 2 Pro at $179.99 is the cheapest.",
        ],
    )
    print(f"Created dataset with {len(eval_dataset)} test samples")

    # --- Part 2: Run RAGAS evaluation ---
    print("\n--- Part 2: Running RAGAS Evaluation ---")
    print("(This calls the OpenAI API - may take a moment)\n")

    try:
        results = evaluate_rag_system(eval_dataset)

        print("RAG Evaluation Results:")
        for metric_name, score in results.items():
            # Handle NaN scores gracefully
            if score != score:  # NaN check
                print(f"  {metric_name:20s} N/A (insufficient data)")
            else:
                print(f"  {metric_name:20s} {score:.3f}")
    except Exception as e:
        print(f"RAGAS evaluation error: {e}")
        print("(Ensure ragas and datasets packages are installed)")

    # --- Part 3: Custom LLM-as-judge ---
    print("\n--- Part 3: Custom LLM-as-Judge Evaluation ---")
    # NOTE: the judge call (lines ~282-292) was not visible in the clips;
    # this scores the first sample from the dataset above.
    scores = evaluate_response_quality(
        question=eval_dataset[0]["user_input"],
        answer=eval_dataset[0]["response"],
        context=eval_dataset[0]["retrieved_contexts"][0],
    )
    print("LLM-as-Judge Scores:")
    print(f"  Accuracy:     {scores.get('accuracy', 'N/A')}/5")
    print(f"  Completeness: {scores.get('completeness', 'N/A')}/5")
    print(f"  Clarity:      {scores.get('clarity', 'N/A')}/5")
    print(f"  Reasoning:    {scores.get('reasoning', 'N/A')}")

    # --- Part 4: RAGTestSuite (using a mock chain for demo) ---
    print("\n--- Part 4: RAGTestSuite Demo ---")
    print("(In production, pass your actual rag_chain from 03_rag_pipeline.py)")

    # Simple mock chain for standalone demo
    class MockRAGChain:
        """Simulates a RAG chain for demonstration purposes."""
        def invoke(self, question: str) -> str:
            responses = {
                "Best noise canceling?": (
                    "The Sony WH-1000XM5 offers industry-leading "
                    "noise cancellation at $349.99."
                ),
                "Cheapest laptop?": (
                    "The Dell XPS 15 at $1,799.99 is our most "
                    "affordable laptop with an OLED display."
                ),
            }
            return responses.get(question, "I don't have that information.")

    test_suite = RAGTestSuite(MockRAGChain())

    test_suite.add_test(
        "Best noise canceling?",
        expected_keywords=["Sony", "WH-1000XM5", "noise"],
    )
    test_suite.add_test(
        "Cheapest laptop?",
        expected_keywords=["Dell", "XPS", "$1,799.99"],
    )

    results = test_suite.run_tests()

    passed = sum(1 for r in results if r["passed"])
    print(f"\nTest Results: {passed}/{len(results)} passed")
    for r in results:
        status = "\u2713 PASS" if r["passed"] else "X FAIL"
        print(f"  {status}: {r['question']}")
        print(f"        Response: {r['response'][:100]}...")


# Expected output (from the video):
# --- Part 1: Preparing Evaluation Dataset ---
# Created dataset with 3 test samples
# --- Part 2: Running RAGAS Evaluation ---
# RAG Evaluation Results:
#   faithfulness         0.611
#   answer_relevancy     0.403
#   context_precision    0.667
#   context_recall       0.667
# --- Part 3: Custom LLM-as-Judge Evaluation ---
#   Completeness: 3/5
#   Clarity:      5/5
#   Reasoning:    The answer is accurate and clear, but it's not complete. The response
#                 only mentions the battery life with ANC enabled, but ... up to 40 hours ...
# --- Part 4: RAGTestSuite Demo ---
# Test Results: 2/2 passed
#   PASS: Best noise canceling?
#   PASS: Cheapest laptop?
