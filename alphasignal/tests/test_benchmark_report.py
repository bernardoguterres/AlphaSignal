"""The benchmark distinguishes missing measurements from measured retrieval scores."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphasignal.scripts import benchmark


def prepare_benchmark(tmp_path, monkeypatch, rankings, questions):
    """Exercise the real benchmark and evaluator with deterministic ranked IDs."""
    (tmp_path / "data").mkdir()
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "retrieval_golden_set.json").write_text(
        json.dumps(questions)
    )
    monkeypatch.setattr(benchmark, "project_root", tmp_path)
    monkeypatch.setattr(benchmark, "load_config", lambda _: {})
    monkeypatch.setattr(benchmark, "build_storage_components", lambda _: (None,) * 3)
    specs, retrievers = [], []
    for name, ranking in rankings.items():
        specs.append({"name": name, "retrieval": "hybrid", "reranking": False})
        if isinstance(ranking, Exception):
            retrievers.append(ranking)
        else:
            retriever = Mock()
            retriever.retrieve.side_effect = lambda query, ids=ranking, **_: [
                SimpleNamespace(chunk_id=chunk_id) for chunk_id in ids if query == "q0"
            ]
            retrievers.append(retriever)
    monkeypatch.setattr(benchmark, "CONFIGS_TO_BENCHMARK", specs)
    monkeypatch.setattr(benchmark, "HybridRetriever", Mock(side_effect=retrievers))
    return tmp_path / "data" / "benchmark_results.json"


@pytest.mark.parametrize("include_measured_zero", [True, False])
def test_failed_benchmark_cannot_win(
    tmp_path, monkeypatch, capsys, include_measured_zero
):
    rankings = {"failed": RuntimeError("retrieval unavailable")}
    if include_measured_zero:
        rankings["zero"] = []
    path = prepare_benchmark(
        tmp_path,
        monkeypatch,
        rankings,
        [{"question": "q0", "relevant_chunk_ids": ["r"]}],
    )
    status = benchmark.main()
    output = capsys.readouterr().out
    results = json.loads(path.read_text())["results"]
    assert results[0]["error"] == "retrieval unavailable"
    for field in ("mrr_at_10", "ndcg_at_5", "hit_at_3", "avg_latency_ms"):
        assert results[0][field] is None
    assert status == 1
    assert "retrieval unavailable" in output
    if include_measured_zero:
        assert results[1]["mrr_at_10"] == 0.0
        assert results[1]["num_queries"] == 1
        assert "Best completed configuration: zero" in output
    else:
        assert "No configuration completed" in output
        assert "Best configuration:" not in output


def test_best_configuration_uses_unrounded_scores(tmp_path, monkeypatch, capsys):
    questions = [{"question": f"q{i}", "relevant_chunk_ids": ["r"]} for i in range(32)]
    path = prepare_benchmark(
        tmp_path,
        monkeypatch,
        {"weaker": ["x"] * 9 + ["r"], "stronger": ["x"] * 8 + ["r"]},
        questions,
    )
    status = benchmark.main()
    results = json.loads(path.read_text())["results"]
    assert [row["mrr_at_10"] for row in results] == pytest.approx([1 / 320, 1 / 288])
    assert status == 0
    assert "Best configuration: stronger" in capsys.readouterr().out


@pytest.mark.parametrize("labels", [[], "relevant", [" "]])
def test_unusable_labels_stop_before_retrieval(tmp_path, monkeypatch, capsys, labels):
    path = prepare_benchmark(
        tmp_path, monkeypatch, {}, [{"question": "q0", "relevant_chunk_ids": labels}]
    )
    assert benchmark.main() == 1
    assert "relevant_chunk_ids" in capsys.readouterr().out
    benchmark.HybridRetriever.assert_not_called()
    assert not path.exists()


def test_report_counts_only_judged_questions(tmp_path, monkeypatch, capsys):
    path = prepare_benchmark(
        tmp_path,
        monkeypatch,
        {"perfect": ["r"]},
        [
            {"question": "q0", "relevant_chunk_ids": ["r"]},
            {"question": "q1", "relevant_chunk_ids": []},
        ],
    )
    assert benchmark.main() == 0
    report = json.loads(path.read_text())
    assert report["num_questions"] == 2
    assert report["num_annotated"] == report["results"][0]["num_queries"] == 1
    assert report["results"][0]["mrr_at_10"] == 1.0
    assert "Metrics cover only the annotated questions" in capsys.readouterr().out


def test_label_revision_is_fixed_across_configurations(tmp_path, monkeypatch):
    path = prepare_benchmark(
        tmp_path,
        monkeypatch,
        {"first": ["r"], "repeat": ["r"]},
        [{"question": "q0", "relevant_chunk_ids": ["r"]}],
    )
    gold = tmp_path / "evaluation" / "retrieval_golden_set.json"

    def amend_labels(query, **_):
        assert query == "q0"
        gold.write_text(json.dumps([{"question": "q0", "relevant_chunk_ids": ["v2"]}]))
        return [SimpleNamespace(chunk_id="r")]

    retriever = Mock()
    retriever.retrieve.side_effect = amend_labels
    monkeypatch.setattr(benchmark, "HybridRetriever", lambda *args: retriever)

    assert benchmark.main() == 0
    assert retriever.retrieve.call_count == 2
    results = json.loads(path.read_text())["results"]
    assert [row["mrr_at_10"] for row in results] == [1.0, 1.0]
