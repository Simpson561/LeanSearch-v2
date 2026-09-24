from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from leansearchv2.imo_eval.benchmark import load_imo_leanproofbench
from leansearchv2.imo_eval.prompts import initial_messages
from leansearchv2.minif2f_eval.model import AnthropicVertexToolClient
from leansearchv2.minif2f_eval.prompts import tools_for_system
from leansearchv2.minif2f_eval.retrieval import query_mode_for_system
from leansearchv2.minif2f_eval.schema import ProtocolConfig


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "external" / "superhuman" / "imobench" / "lean_proof_bench.csv"


def test_loads_exact_basic_subset_without_solution_leakage() -> None:
    problems = load_imo_leanproofbench(CSV, subset="basic")

    assert len(problems) == 30
    assert [problem.problem_id for problem in problems[:5]] == [
        "PB-Basic-001",
        "PB-Basic-002",
        "PB-Basic-003",
        "PB-Basic-004",
        "PB-Basic-005",
    ]
    assert all(problem.formal_statement.endswith(":= sorry") for problem in problems)
    assert all("Solution:" not in problem.header for problem in problems)
    rendered = json.dumps(initial_messages(problems[0]), ensure_ascii=False)
    assert "Grading guidelines" not in rendered
    assert "By taking $x = 0$" not in rendered


def test_first5_config_has_requested_tool_budgets() -> None:
    payload = yaml.safe_load(
        (ROOT / "configs" / "imo_basic_sonnet5_tool_graph_first5.yaml").read_text()
    )
    protocol = ProtocolConfig.from_dict(payload["protocol"])

    assert payload["experiment"]["limit"] == 5
    assert protocol.max_compiler_calls_per_attempt == 8
    assert protocol.max_query_calls_per_attempt == 8
    assert protocol.query_top_k == 10
    assert protocol.retrieval["rank_fusion"] == "qwen_ppr_zscore"
    assert protocol.model["effort"] == "high"


def test_standard_and_graph_first5_configs_are_a_controlled_ablation() -> None:
    graph = yaml.safe_load(
        (ROOT / "configs" / "imo_basic_sonnet5_tool_graph_first5.yaml").read_text()
    )
    standard = yaml.safe_load(
        (ROOT / "configs" / "imo_basic_sonnet5_tool_standard_first5.yaml").read_text()
    )

    assert graph["experiment"]["system"] == "compiler_plus_graph_query"
    assert standard["experiment"]["system"] == "compiler_plus_standard_query"
    assert graph["protocol"] == standard["protocol"] | {
        "systems": ["compiler_plus_graph_query"]
    }
    assert standard["protocol"]["systems"] == ["compiler_plus_standard_query"]


def test_query_system_labels_select_distinct_hidden_backends() -> None:
    assert query_mode_for_system("compiler_plus_standard_query") == "standard"
    assert query_mode_for_system("compiler_plus_graph_query") == "graph"


def test_basic30_abc_configs_are_controlled() -> None:
    paths = {
        "compiler_only": "imo_basic30_sonnet5_compiler8.yaml",
        "compiler_plus_standard_query": "imo_basic30_sonnet5_standard8.yaml",
        "compiler_plus_graph_query": "imo_basic30_sonnet5_graph8.yaml",
    }
    configs = {
        system: yaml.safe_load((ROOT / "configs" / filename).read_text())
        for system, filename in paths.items()
    }
    for system, payload in configs.items():
        assert payload["experiment"]["limit"] == 30
        assert payload["experiment"]["offset"] == 0
        assert payload["experiment"]["system"] == system
        assert payload["protocol"]["max_compiler_calls_per_attempt"] == 8
        assert payload["protocol"]["query_top_k"] == 10
        assert payload["protocol"]["systems"] == [system]
    assert configs["compiler_only"]["protocol"]["max_query_calls_per_attempt"] == 0
    assert configs["compiler_plus_standard_query"]["protocol"]["max_query_calls_per_attempt"] == 8
    assert configs["compiler_plus_graph_query"]["protocol"]["max_query_calls_per_attempt"] == 8

    reference_experiment = dict(configs["compiler_only"]["experiment"])
    reference_protocol = dict(configs["compiler_only"]["protocol"])
    for payload in configs.values():
        experiment = dict(payload["experiment"])
        protocol = dict(payload["protocol"])
        for key in ("system", "output_dir"):
            experiment.pop(key)
            reference_experiment.pop(key, None)
        for key in ("max_query_calls_per_attempt", "systems"):
            protocol.pop(key)
            reference_protocol.pop(key, None)
        assert experiment == reference_experiment
        assert protocol == reference_protocol


def test_top50_round32_config_changes_only_requested_budgets() -> None:
    baseline = yaml.safe_load(
        (ROOT / "configs" / "imo_basic_sonnet5_tool_graph_first5.yaml").read_text()
    )
    expanded = yaml.safe_load(
        (
            ROOT
            / "configs"
            / "imo_basic_sonnet5_tool_graph_top50_round32_first5.yaml"
        ).read_text()
    )
    baseline_protocol = dict(baseline["protocol"])
    expanded_protocol = dict(expanded["protocol"])

    assert expanded_protocol["max_compiler_calls_per_attempt"] == 32
    assert expanded_protocol["max_query_calls_per_attempt"] == 32
    assert expanded_protocol["query_top_k"] == 50
    assert expanded_protocol["attempt_timeout_s"] == 115200
    for key in (
        "model",
        "retrieval",
        "compiler",
        "prompt_template",
        "stagnation_repeat_limit",
        "compiler_timeout_s",
        "max_tokens",
        "base_seed",
    ):
        assert expanded_protocol[key] == baseline_protocol[key]


class _Messages:
    def __init__(self) -> None:
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_1",
                    name="search_mathlib",
                    input={"query": "finite set extensionality"},
                )
            ],
            usage=SimpleNamespace(
                input_tokens=123,
                output_tokens=456,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            ),
            stop_reason="tool_use",
        )


class _Client:
    def __init__(self) -> None:
        self.messages = _Messages()


def test_anthropic_vertex_client_preserves_native_tool_calls() -> None:
    fake = _Client()
    client = AnthropicVertexToolClient(
        project_id="project",
        region="global",
        model="claude-sonnet-5",
        effort="high",
        client=fake,
    )
    messages = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Prove it."},
    ]
    completion = asyncio.run(
        client.complete(
            messages,
            tools_for_system("compiler_plus_graph_query"),
            {"max_tokens": 65536, "tool_choice": "required", "effort": "high"},
            7,
        )
    )

    assert completion.tool_calls[0].name == "search_mathlib"
    assert json.loads(completion.tool_calls[0].arguments) == {
        "query": "finite set extensionality"
    }
    assert completion.usage["input_tokens"] == 123
    assert fake.messages.kwargs["output_config"] == {"effort": "high"}
    assert fake.messages.kwargs["tool_choice"] == {"type": "any"}
    assert "temperature" not in fake.messages.kwargs
    assert "thinking" not in fake.messages.kwargs
