
from types import SimpleNamespace

from app.graph.builder import prepare_analysis_batches_node


def test_prepare_analysis_batches_uses_eligible_postings(monkeypatch):
    monkeypatch.setattr(
        "app.graph.builder.get_settings",
        lambda: SimpleNamespace(ANALYSIS_BATCH_SIZE=2),
    )

    state = {
        "eligible_postings": [
            {"posting_id": "1"},
            {"posting_id": "2"},
            {"posting_id": "3"},
        ],
        "postings": [
            {"posting_id": "1"},
            {"posting_id": "2"},
            {"posting_id": "3"},
            {"posting_id": "4"},
        ],
        "batch_results": [{"old": "result"}],
    }

    result = prepare_analysis_batches_node(state)

    assert [len(batch) for batch in result["analysis_batches"]] == [2, 1]
    assert result["batch_results"] == []
    assert result["execution_status"] == "analysis_batches_ready"

    batch_ids = [
        posting["posting_id"]
        for batch in result["analysis_batches"]
        for posting in batch
    ]

    assert batch_ids == ["1", "2", "3"]
