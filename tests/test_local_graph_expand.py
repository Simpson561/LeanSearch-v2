from types import SimpleNamespace

import scipy.sparse as sp

from leansearchv2.graph.local_expand import expand_declaration_graph
from leansearchv2.imo_eval.prompts import tools_for_system
from leansearchv2.minif2f_eval.retrieval import query_mode_for_system


def _fixture():
    names = ["Seed.a", "Seed.b", "Dep.x", "Concept.y", "General.z", "Bridge.w"]
    adjacency = [
        {2: 1.0, 3: 1.0},
        {5: 1.0},
        {},
        {},
        {0: 1.0},
        {0: 1.0},
    ]
    matrix = sp.csr_matrix(
        (
            [1.0, 1.0, 1.0, 1.0, 1.0],
            ([0, 0, 1, 4, 5], [2, 3, 5, 0, 0]),
        ),
        shape=(6, 6),
    )
    artifact = SimpleNamespace(
        adjacency=adjacency,
        node_names=names,
        name_to_node={name: i for i, name in enumerate(names)},
    )
    metadata = [
        {"name": name.split("."), "type": f"Type of {name}", "kind": kind}
        for name, kind in zip(
            names,
            ["theorem", "theorem", "theorem", "definition", "theorem", "theorem"],
            strict=True,
        )
    ]
    return artifact, metadata, matrix.transpose().tocsr()


def test_fixed_intents_use_dep_and_inverse_views():
    artifact, metadata, reverse = _fixture()
    prereqs = expand_declaration_graph(
        artifact=artifact,
        metadata=metadata,
        reverse_adjacency=reverse,
        seeds=["Seed.a"],
        intent="prerequisites",
        max_hops=1,
        top_k=10,
    )
    assert {row["declaration"] for row in prereqs} == {"Dep.x", "Concept.y"}
    assert all(row["relation_type"] == "dependency" for row in prereqs)
    general = expand_declaration_graph(
        artifact=artifact,
        metadata=metadata,
        reverse_adjacency=reverse,
        seeds=["Seed.a"],
        intent="generalization",
        max_hops=1,
        top_k=10,
    )
    assert {row["declaration"] for row in general} == {"General.z", "Bridge.w"}
    assert all(row["relation_type"] == "dependent" for row in general)


def test_g1_and_g2_tool_contracts_are_frozen():
    g1 = tools_for_system("compiler_plus_graph_query_expand_g1")
    g2 = tools_for_system("compiler_plus_graph_query_expand_g2")
    assert [tool["function"]["name"] for tool in g1] == [
        "compile_lean", "search_mathlib", "graph_expand"
    ]
    assert query_mode_for_system("compiler_plus_graph_query_expand_g2") == "graph"
    assert g1[-1]["function"]["parameters"]["properties"]["intent"]["enum"] == [
        "prerequisites"
    ]
    assert g2[-1]["function"]["parameters"]["properties"]["intent"]["enum"] == [
        "prerequisites", "concept", "generalization", "bridge"
    ]
