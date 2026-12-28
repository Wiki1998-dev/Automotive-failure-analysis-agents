"""Whole graph with a scripted LLM, plus approval, validation and shutdown."""

import builtins
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import config
from agents.validator_agent import ValidatorAgent
from core.logger import read_audit_log
from core.schemas import (AgentOpinion, ComparativeReview, EvidenceReport, FinalSynthesis,
                          ValidationIssue, ValidationReport)
from mcp_servers import analysis_server, automation_server, knowledge_server
from orchestrator import nodes
from orchestrator.context import PipelineContext
from orchestrator.graph import build_graph

ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    """Returns a canned object per schema; validation reports are scripted."""

    def __init__(self, *validations):
        self.validations, self.prompts = list(validations), []

    def generate_structured(self, prompt, schema, system=""):
        self.prompts.append((schema.__name__, prompt))
        if schema is ValidationReport:
            return self.validations.pop(0)
        return {
            EvidenceReport: lambda: EvidenceReport(task_id="t", scenario_summary="s", similar_incidents=[],
                                                   relevant_requirements=[], evidence_gaps=[]),
            AgentOpinion: lambda: AgentOpinion(agent_name="x", key_findings=[], claims=[], confidence=.5,
                                               evidence_refs=[], open_questions=[]),
            ComparativeReview: lambda: ComparativeReview(
                agreements=[], disagreements=[], weak_claims=[], unsupported_claims=[],
                additional_evidence_needed=[], synthesis_guidance=[]),
            FinalSynthesis: lambda: FinalSynthesis(final_summary="summary", accepted_findings=["f"],
                                                   rejected_findings=[], unresolved_points=[],
                                                   recommended_next_steps=["n"]),
        }[schema]()


class NoDocs:
    def search(self, *a, **k):
        return []


def report(passed, *issues, ok=1, bad=0):
    return ValidationReport(passed=passed, supported_claims=ok, unsupported_claims=bad, issues=[
        ValidationIssue(severity=s, description=d, recommendation="fix it") for s, d in issues])


def answer(monkeypatch, *lines):
    lines = list(lines)

    def fake_input(_=""):
        if not lines:
            raise EOFError
        return lines.pop(0)
    monkeypatch.setattr(builtins, "input", fake_input)


def run(llm, task_id, request="Investigate SC-042"):
    return build_graph().invoke(
        {"task_id": task_id, "user_request": request, "retry_count": 0},
        config={"configurable": {"pipeline_ctx": PipelineContext(llm=llm, adapter=NoDocs())}})


@pytest.mark.parametrize("parallel", [False, True])
def test_approved_run_writes_report_and_ticket(monkeypatch, parallel):
    monkeypatch.setattr(config, "PARALLEL_SPECIALISTS", parallel)
    answer(monkeypatch, "approve")
    final = run(FakeLLM(report(True)), f"RUN-{parallel}")
    assert [r["success"] for r in final["automation_results"]] == [True, True]
    assert (automation_server.REPORT_DIR / f"RUN-{parallel}.md").exists()


def test_retry_receives_validator_feedback(monkeypatch):
    answer(monkeypatch, "reject", "no")
    llm = FakeLLM(report(False, ("warning", "REQ-7 IS NOT CITED")), report(True))
    run(llm, "RETRY")
    first, second = [p for n, p in llm.prompts if n == "FinalSynthesis"]
    assert "REQ-7 IS NOT CITED" not in first
    assert "REQ-7 IS NOT CITED" in second


def test_two_retries_then_human(monkeypatch):
    answer(monkeypatch, "reject", "no")
    llm = FakeLLM(*[report(False)] * 3)
    run(llm, "MAXRETRY")
    assert sum(n == "FinalSynthesis" for n, _ in llm.prompts) == 3


def test_lowercase_scenario_id_is_loaded(monkeypatch):
    answer(monkeypatch, "reject", "no")
    llm = FakeLLM(report(True))
    run(llm, "LOWER", "investigate sc-042 please")
    assert "road reflections" in llm.prompts[0][1]


@pytest.mark.parametrize("lines,decision", [
    (["aprove", "approve"], "approve"), (["YES"], "approve"), (["y"], "approve"),
    (["", "no", "bad data"], "reject"), ([], "reject"), (["what?"], "reject")])
def test_approval_prompt(monkeypatch, lines, decision):
    """Typos ask again; end of input is never an approval."""
    answer(monkeypatch, *lines)
    assert nodes.human_approval({"task_id": "ASK"})["human_decision"] == decision


@pytest.mark.parametrize("rep,passed", [
    (report(True, ("critical", "x")), False), (report(True, ok=6, bad=4), False),
    (report(True, ok=7, bad=3), True), (report(True, ("warning", "x")), True),
    (report(False), False), (report(True, ok=0), True)])
def test_pass_criteria_are_enforced(rep, passed):
    assert ValidatorAgent(FakeLLM(rep)).run("V", {}, {}, {}).passed is passed


def test_failed_action_is_audited(monkeypatch):
    from agents import automation_agent
    monkeypatch.setattr(automation_agent, "_save_report", lambda **k: (_ for _ in ()).throw(OSError("disk full")))
    automation_agent.AutomationAgent().run("DISK", {}, "r")
    assert any(e["status"] == "error" and "disk full" in json.dumps(e) for e in read_audit_log("DISK"))


@pytest.mark.parametrize("server", [analysis_server, automation_server, knowledge_server])
def test_servers_expose_an_asgi_app(server):
    assert callable(server.app)


def test_knowledge_server_builds_its_own_adapter(monkeypatch):
    import rag.setup
    monkeypatch.setattr(knowledge_server, "_adapter", None)
    monkeypatch.setattr(rag.setup, "build_knowledge_adapter", lambda: NoDocs())
    assert knowledge_server.find_similar_incidents("q") == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_sigterm_during_an_audit_write_is_logged(tmp_path):
    """SIGTERM arrives while the audit lock is held: must exit, not deadlock."""
    code = textwrap.dedent(f"""
        import os, signal, sys
        sys.path.insert(0, {str(ROOT)!r})
        from pathlib import Path
        import config
        config.AUDIT_LOG = Path({str(tmp_path)!r}) / "e.jsonl"
        import main
        from core import logger
        def build(force_reingest=False):
            with logger._audit_lock:
                os.kill(os.getpid(), signal.SIGTERM)
                signal.pause()
        main.build_knowledge_adapter = build
        sys.argv = ["main.py", "--task-id", "TERM"]
        main.main()
    """)
    p = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
    assert p.returncode == 128 + signal.SIGTERM, p.stderr
    assert "investigation_aborted" in (tmp_path / "e.jsonl").read_text()
