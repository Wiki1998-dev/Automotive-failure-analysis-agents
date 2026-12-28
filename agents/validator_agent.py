"""
Validator Agent.

Cross-checks the final synthesis against the evidence and
specialist opinions to detect overclaims or unsupported conclusions.
"""

import json
from core.llm import LLM
from core.skill_loader import load_skill
from core.schemas import ValidationIssue, ValidationReport
from core.logger import log_event


# Pass criteria from skills/validator_agent.md that can be checked in code
MAX_UNSUPPORTED_FRACTION = 0.30


def enforce_pass_criteria(report: ValidationReport) -> ValidationReport:
    """
    Overrule a "passed" verdict that contradicts the report's own contents;
    small models often return passed=true next to critical issues.
    """
    if not report.passed:
        return report

    reasons = []
    if any(i.severity == "critical" for i in report.issues):
        reasons.append("the report lists a critical issue")
    total = report.supported_claims + report.unsupported_claims
    if total > 0 and report.unsupported_claims / total > MAX_UNSUPPORTED_FRACTION:
        reasons.append(f"{report.unsupported_claims} of {total} claims are unsupported")

    if reasons:
        report.passed = False
        report.issues.append(ValidationIssue(
            severity="warning",
            description="Verdict changed from passed to failed: " + " and ".join(reasons) + ".",
            recommendation="Resolve the listed issues before accepting the synthesis.",
        ))
    return report


class ValidatorAgent:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.skill = load_skill("validator_agent")

    def run(
        self,
        task_id: str,
        evidence_report: dict,
        final_synthesis: dict,
        comparative_review: dict,
    ) -> ValidationReport:
        log_event("agent_start", "validator_agent", task_id)

        prompt = f"""
You are validating the final synthesis for investigation {task_id}.

Evidence Report:
{json.dumps(evidence_report, indent=2)}

Final Synthesis:
{json.dumps(final_synthesis, indent=2)}

Critic's Comparative Review:
{json.dumps(comparative_review, indent=2)}

Check every accepted finding in the synthesis against the evidence.
Count how many claims are supported vs unsupported.
Flag any contradictions, overclaims, or missing citations.
Produce a ValidationReport as JSON.
"""

        report = self.llm.generate_structured(
            prompt=prompt,
            schema=ValidationReport,
            system=self.skill,
        )
        report = enforce_pass_criteria(report)

        log_event(
            "agent_complete",
            "validator_agent",
            task_id,
            data={
                "passed": report.passed,
                "supported": report.supported_claims,
                "unsupported": report.unsupported_claims,
                "issues": len(report.issues),
            },
        )

        return report
