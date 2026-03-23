"""Minimal offline Mesa-LLM demo using mocked LLM completions.

This script runs a tiny language-driven model without external API calls.
It is useful for proposal evidence when you want to demonstrate Mesa-LLM
integration quickly and reproducibly.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
from litellm import Choices, Message, ModelResponse
from mesa import Model

from mesa_llm import module_llm
from mesa_llm.llm_agent import LLMAgent
from mesa_llm.reasoning.cot import CoTReasoning


def build_mock_response(content: str) -> ModelResponse:
    return ModelResponse(
        id="offline-demo-response",
        created=0,
        model="openai/mock-model",
        object="chat.completion",
        choices=[Choices(message=Message(role="assistant", content=content))],
    )


class DemoLLMAgent(LLMAgent):
    """LLM-powered agent whose decisions are served by a mocked backend."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Alternate behavior through state transitions.
        self.hunger_state = "hungry"

    def step(self) -> None:
        state_before = self.hunger_state
        prompt = (
            "You are in a demo Mesa-LLM ecosystem simulation. "
            f"Agent {self.unique_id} state={state_before}. "
            "Choose one action: eat or rest."
        )
        plan = self.reasoning.plan(prompt=prompt, selected_tools=[])
        tool_results = self.apply_plan(plan)
        decision = self._extract_decision(str(plan))

        if decision == "eat":
            self.hunger_state = "full"
        else:
            self.hunger_state = "hungry"

        self.model.step_records.append(
            {
                "step": int(self.model.steps),
                "agent_id": int(self.unique_id),
                "state_before": state_before,
                "decision": decision,
                "state_after": self.hunger_state,
                "plan": str(plan),
                "tool_calls": len(tool_results),
            }
        )

    @staticmethod
    def _extract_decision(plan_text: str) -> str:
        lowered = plan_text.lower()
        if "eat" in lowered:
            return "eat"
        return "rest"


class DemoModel(Model):
    """A tiny model with multiple LLM agents and deterministic mocked outputs."""

    def __init__(self) -> None:
        super().__init__(rng=42)
        self.step_records: list[dict[str, int | str]] = []

        created_agents = DemoLLMAgent.create_agents(
            model=self,
            n=5,
            reasoning=CoTReasoning,
            llm_model="openai/gpt-4o-mini",
            system_prompt="You are a concise research assistant in an ABM demo.",
            internal_state=["adaptive", "ecosystem-aware"],
            vision=0,
        )

        # Stagger initial states so per-step counts vary.
        for idx, agent in enumerate(created_agents.to_list()):
            agent.hunger_state = "hungry" if idx % 2 == 0 else "full"

    def step(self) -> None:
        self.agents.shuffle_do("step")


def run_demo(steps: int = 5) -> tuple[list[dict[str, int | str]], int]:
    # ModuleLLM enforces provider key presence; use a dummy value for offline mode.
    os.environ.setdefault("OPENAI_API_KEY", "dummy-offline-key")

    completion_calls = {"count": 0}

    def fake_completion(**kwargs):
        completion_calls["count"] += 1
        call_index = completion_calls["count"]
        messages = kwargs.get("messages", [])
        joined = "\n".join(str(m.get("content", "")) for m in messages)

        if call_index % 2 == 1:
            # CoT planning pass.
            matches = re.findall(r"state=(hungry|full)", joined)
            state = matches[-1] if matches else "hungry"

            action = "eat" if state == "hungry" else "rest"
            content = (
                f"Thought 1: I observe my state is {state}.\\n"
                "Thought 2: I should choose a biologically plausible action.\\n"
                f"Thought 3: The best immediate choice is {action}.\\n"
                f"Thought 4: I commit to {action} this step.\\n"
                f"Action: {action}"
            )
        else:
            # Execution pass. No tool calls are emitted in this minimal demo.
            action = "eat" if "action: eat" in joined.lower() else "rest"
            content = f"Execution acknowledged: selected action={action}."

        return build_mock_response(content)

    # Monkeypatch the litellm completion symbol used by ModuleLLM.
    original_completion = module_llm.completion
    module_llm.completion = fake_completion

    try:
        model = DemoModel()
        for _ in range(steps):
            model.step()
    finally:
        module_llm.completion = original_completion

    return model.step_records, completion_calls["count"]


def write_artifacts(
    step_records: list[dict[str, int | str]], completion_call_count: int
) -> Path:
    output_dir = Path(__file__).parent / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "minimal_offline_llm_demo_steps.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "agent_id", "tool_calls", "plan"])
        writer.writeheader()
        for row in step_records:
            writer.writerow(
                {
                    "step": row["step"],
                    "agent_id": row["agent_id"],
                    "tool_calls": row["tool_calls"],
                    "plan": row["plan"],
                }
            )

    decision_csv_path = output_dir / "minimal_offline_llm_demo_decisions.csv"
    with decision_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "agent_id",
                "state_before",
                "decision",
                "state_after",
            ],
        )
        writer.writeheader()
        for row in step_records:
            writer.writerow(
                {
                    "step": row["step"],
                    "agent_id": row["agent_id"],
                    "state_before": row["state_before"],
                    "decision": row["decision"],
                    "state_after": row["state_after"],
                }
            )

    decision_counts_by_step: dict[int, dict[str, int]] = {}
    for row in step_records:
        step = int(row["step"])
        decision = str(row["decision"])
        decision_counts_by_step.setdefault(step, {"eat": 0, "rest": 0})
        decision_counts_by_step[step][decision] += 1

    counts_csv_path = output_dir / "minimal_offline_llm_demo_decision_counts.csv"
    with counts_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "eat", "rest"])
        writer.writeheader()
        for step in sorted(decision_counts_by_step):
            writer.writerow(
                {
                    "step": step,
                    "eat": decision_counts_by_step[step]["eat"],
                    "rest": decision_counts_by_step[step]["rest"],
                }
            )

    plot_stacked_decisions(decision_counts_by_step, output_dir)

    summary_path = output_dir / "minimal_offline_llm_demo_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("Mesa-LLM minimal offline demo\n")
        f.write(f"steps_executed: {len(decision_counts_by_step)}\n")
        f.write(f"agents: {len({int(r['agent_id']) for r in step_records})}\n")
        f.write(f"llm_completion_calls: {completion_call_count}\n")
        f.write("tracked_metric: decision counts per step (eat vs rest)\n")
        f.write("notes: LLM responses mocked; no external API calls used.\n")

    return output_dir


def plot_stacked_decisions(
    decision_counts_by_step: dict[int, dict[str, int]], output_dir: Path
) -> None:
    steps = sorted(decision_counts_by_step)
    eat_counts = [decision_counts_by_step[s]["eat"] for s in steps]
    rest_counts = [decision_counts_by_step[s]["rest"] for s in steps]

    plt.figure(figsize=(8, 4.5))
    plt.bar(steps, eat_counts, label="eat")
    plt.bar(steps, rest_counts, bottom=eat_counts, label="rest")
    plt.title("Mesa-LLM Offline Demo: Agent Decisions per Step")
    plt.xlabel("Step")
    plt.ylabel("Number of Agents")
    plt.xticks(steps)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "minimal_offline_llm_demo_decisions_stacked.png", dpi=170)
    plt.close()


if __name__ == "__main__":
    records, calls = run_demo(steps=5)
    artifacts_dir = write_artifacts(records, calls)
    print(f"Demo completed. Artifacts written to: {artifacts_dir}")
