"""
Prompt Evaluator
AI-powered evaluation of prompt quality and response quality.
Uses Claude-as-judge with configurable rubrics and test suites.
"""

import json
import re
from typing import Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_RUBRIC = {
    "accuracy":      {"weight": 0.3, "description": "Is the response factually correct and precise?"},
    "completeness":  {"weight": 0.2, "description": "Does it fully address all aspects of the prompt?"},
    "clarity":       {"weight": 0.2, "description": "Is the response clear, well-structured, and easy to understand?"},
    "relevance":     {"weight": 0.15, "description": "Does it stay on topic without unnecessary content?"},
    "helpfulness":   {"weight": 0.15, "description": "Is the response genuinely useful for the intended purpose?"},
}


class PromptEvaluator:
    def __init__(self, judge_model: str = "claude-haiku-4-5-20251001"):
        self.judge_model = judge_model

    def evaluate_response(
        self,
        prompt_content: str,
        response: str,
        expected: Optional[str] = None,
        rubric: Optional[dict] = None,
        context: Optional[str] = None,
    ) -> dict:
        """
        Score a response using Claude-as-judge.
        Returns per-dimension scores and overall weighted score.
        """
        import anthropic
        client = anthropic.Anthropic()

        rubric = rubric or DEFAULT_RUBRIC
        rubric_text = "\n".join(
            f"- {dim} (weight {cfg['weight']}): {cfg['description']}"
            for dim, cfg in rubric.items()
        )

        expected_section = f"\nExpected/Reference answer:\n{expected}" if expected else ""
        context_section = f"\nContext: {context}" if context else ""

        judge_prompt = f"""You are an expert evaluator scoring AI response quality.

Prompt given to AI:
{prompt_content}
{expected_section}
{context_section}

AI Response to evaluate:
{response}

Score on these dimensions (each 0.0-10.0):
{rubric_text}

Respond ONLY with valid JSON:
{{
  "scores": {{
    {', '.join(f'"{dim}": <score>' for dim in rubric)}
  }},
  "overall": <weighted average 0.0-10.0>,
  "strengths": ["what the response does well"],
  "weaknesses": ["what could be improved"],
  "verdict": "excellent|good|acceptable|poor|very_poor",
  "one_line_summary": "brief evaluation summary"
}}"""

        try:
            response_obj = client.messages.create(
                model=self.judge_model,
                max_tokens=1024,
                messages=[{"role": "user", "content": judge_prompt}]
            )
            raw = response_obj.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1].replace("json", "").strip()
            result = json.loads(raw)

            # Compute weighted score if not already done
            if "scores" in result and rubric:
                weighted = sum(
                    result["scores"].get(dim, 0) * cfg["weight"]
                    for dim, cfg in rubric.items()
                )
                result["weighted_score"] = round(weighted, 2)
                result["normalized_score"] = round(weighted / 10, 3)  # 0-1 scale

            return result
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return {"overall": 0, "error": str(e), "weighted_score": 0}

    def run_test_suite(
        self,
        prompt_content: str,
        test_cases: list[dict],
        model: str = "claude-opus-4-5",
        system: str = "",
    ) -> dict:
        """
        Run a prompt against a test suite and evaluate each case.
        test_cases: [{input_vars: {}, expected: "", description: ""}]
        """
        from src.runners.runner import ModelRunner
        runner = ModelRunner()
        results = []
        total_score = 0
        passed = 0

        for i, case in enumerate(test_cases):
            logger.info(f"Test case {i+1}/{len(test_cases)}: {case.get('description', '')}")

            # Render prompt with variables
            rendered = prompt_content
            for key, value in case.get("input_vars", {}).items():
                rendered = rendered.replace(f"{{{{{key}}}}}", str(value))

            # Run the prompt
            run_result = runner.run(rendered, model, system)

            # Evaluate the response
            eval_result = self.evaluate_response(
                prompt_content=rendered,
                response=run_result.response,
                expected=case.get("expected"),
                context=case.get("description"),
            )

            score = eval_result.get("weighted_score", 0)
            passed_threshold = score >= case.get("pass_threshold", 6.0)
            total_score += score
            if passed_threshold:
                passed += 1

            results.append({
                "case_index": i,
                "description": case.get("description", f"Test {i+1}"),
                "input_vars": case.get("input_vars", {}),
                "expected": case.get("expected", ""),
                "response": run_result.response[:500],
                "score": score,
                "passed": passed_threshold,
                "evaluation": eval_result,
                "latency_ms": run_result.latency_ms,
                "cost_usd": run_result.cost_usd,
            })

        avg_score = total_score / max(len(test_cases), 1)
        pass_rate = passed / max(len(test_cases), 1)

        return {
            "model": model,
            "total_cases": len(test_cases),
            "passed": passed,
            "failed": len(test_cases) - passed,
            "pass_rate": round(pass_rate * 100, 1),
            "avg_score": round(avg_score, 2),
            "total_cost_usd": sum(r["cost_usd"] for r in results),
            "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / max(len(results), 1)),
            "results": results,
        }

    def compare_prompts(
        self,
        prompts: list[tuple[str, str]],   # [(name, content), ...]
        test_cases: list[dict],
        model: str = "claude-opus-4-5",
    ) -> dict:
        """A/B test multiple prompt variants against the same test suite."""
        comparison = []
        for name, content in prompts:
            logger.info(f"Evaluating prompt variant: {name}")
            result = self.run_test_suite(content, test_cases, model)
            result["prompt_name"] = name
            result["prompt_preview"] = content[:100] + "..." if len(content) > 100 else content
            comparison.append(result)

        comparison.sort(key=lambda x: x["avg_score"], reverse=True)
        winner = comparison[0]["prompt_name"]

        return {
            "winner": winner,
            "model": model,
            "test_cases": len(test_cases),
            "comparison": comparison,
            "recommendation": f"'{winner}' scores highest with {comparison[0]['avg_score']:.1f}/10 avg and {comparison[0]['pass_rate']}% pass rate",
        }
