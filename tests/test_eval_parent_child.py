import pytest

from eval.bakeoff import summarize_rows
from eval.datasets import EvalQuestion
from eval.experiments import parent_child
from eval.experiments.parent_child import (
    CHILDREN_SEARCHED,
    PARENT_CAP_TOKENS,
    PARENTS_USED,
    PILOT_MIN_GOLDEN_RECALL,
    PILOT_MIN_RECALL,
    Parent,
    context_tokens,
    format_pilot_verdict,
    main,
    parents_as_retrieved,
    pilot_verdict,
    score_question,
    select_parents,
)
from src.ingestion.corpus import CorpusDocument
from src.retrieval.vector import SearchHit
from tests.pdf_fixtures import write_pdf


def hit(rank: int, document: str, page: int) -> SearchHit:
    return SearchHit(
        chunk_id=rank, document=document, pages=(page,), text="x", distance=rank / 100, rank=rank
    )


def question(pages, document="D", dataset="golden", type_="single_fact") -> EvalQuestion:
    return EvalQuestion(
        id="q", dataset=dataset, document=document, question="?", expected_answer="a",
        pages=pages, type=type_,
    )  # fmt: skip


# --- the design as fixed numbers --------------------------------------------------------------


def test_the_design_numbers_are_the_ones_written_in_the_ablation_document() -> None:
    assert (CHILDREN_SEARCHED, PARENTS_USED, PARENT_CAP_TOKENS) == (25, 5, 1500)
    assert (PILOT_MIN_RECALL, PILOT_MIN_GOLDEN_RECALL) == (0.865, 0.974)
    from src.ingestion.chunking import CHILD_MIN_LAST_TOKENS, CHILD_TOKENS

    assert (CHILD_TOKENS, CHILD_MIN_LAST_TOKENS) == (250, 50)


# --- choosing the best 5 distinct pages -------------------------------------------------------


def test_the_first_child_of_a_page_makes_it_a_parent_and_later_children_of_it_are_dropped() -> None:
    hits = [hit(1, "D", 7), hit(2, "D", 7), hit(3, "D", 3), hit(4, "D", 7), hit(5, "D", 9)]
    parents = select_parents(hits)
    assert [(p.page, p.rank, p.child_rank) for p in parents] == [(7, 1, 1), (3, 2, 3), (9, 3, 5)]


def test_the_walk_stops_at_five_pages_even_if_more_children_were_found() -> None:
    hits = [hit(i, "D", i) for i in range(1, 26)]  # 25 children, 25 different pages
    parents = select_parents(hits)
    assert [p.page for p in parents] == [1, 2, 3, 4, 5]
    assert [p.rank for p in parents] == [1, 2, 3, 4, 5]


def test_fewer_than_five_pages_are_never_padded() -> None:
    hits = [hit(i, "D", 1 + i % 2) for i in range(1, 26)]  # 25 children from just 2 pages
    assert [p.page for p in select_parents(hits)] == [2, 1]


def test_the_same_page_number_in_two_documents_is_two_parents() -> None:
    parents = select_parents([hit(1, "A", 4), hit(2, "B", 4), hit(3, "A", 4)])
    assert [(p.document, p.page) for p in parents] == [("A", 4), ("B", 4)]


def test_children_are_walked_from_the_closest_even_if_given_out_of_order() -> None:
    parents = select_parents([hit(3, "D", 30), hit(1, "D", 10), hit(2, "D", 20)])
    assert [p.page for p in parents] == [10, 20, 30]


def test_no_children_give_no_parents() -> None:
    assert select_parents([]) == []


# --- counting recall@5 and MRR on pages --------------------------------------------------------


def parents_on(pages, document="D"):
    return [Parent(document, page, rank, rank) for rank, page in enumerate(pages, start=1)]


def test_recall_is_the_share_of_the_gold_pages_among_the_five_pages() -> None:
    row = score_question(question([3, 7]), parents_on([1, 3, 5, 8, 9]), table=False)
    assert row["recall"] == 0.5  # page 3 found, page 7 not
    assert score_question(question([3, 7]), parents_on([7, 3, 5, 8, 9]), False)["recall"] == 1.0
    assert score_question(question([3]), parents_on([1, 2, 4, 5, 6]), False)["recall"] == 0.0


def test_the_reciprocal_rank_is_one_over_the_rank_of_the_first_gold_page() -> None:
    assert score_question(question([5]), parents_on([5, 1, 2]), False)["rr"] == 1.0
    assert score_question(question([5]), parents_on([1, 2, 5, 4]), False)["rr"] == pytest.approx(
        1 / 3
    )
    assert score_question(question([5, 9]), parents_on([1, 9, 5]), False)["rr"] == 0.5
    assert score_question(question([5]), parents_on([1, 2, 3, 4, 6]), False)["rr"] == 0.0


def test_pages_of_another_document_never_count() -> None:
    wrong_document = parents_on([3, 7], document="OTHER")
    row = score_question(question([3, 7], document="D"), wrong_document, False)
    assert (row["recall"], row["rr"]) == (0.0, 0.0)


def test_a_parent_is_one_retrieved_item_with_one_page() -> None:
    retrieved = parents_as_retrieved(parents_on([4, 8]))
    assert [(r.document, r.pages, r.rank) for r in retrieved] == [("D", [4], 1), ("D", [8], 2)]


def test_a_scored_question_has_the_keys_the_bakeoff_summaries_expect() -> None:
    rows = [
        score_question(question([1], dataset="golden"), parents_on([1]), table=True),
        score_question(question([2], dataset="financebench"), parents_on([9]), table=False),
    ]
    summary = summarize_rows(rows)
    assert summary["all"]["recall"] == 0.5 and summary["golden"]["recall"] == 1.0
    assert summary["financebench"]["n"] == 1 and summary["table"]["n"] == 1


# --- the context handed to the model ------------------------------------------------------------


def test_each_page_is_capped_at_1500_tokens_and_a_question_at_five_pages() -> None:
    tokens = {("D", 1): 800, ("D", 2): 2400, ("D", 3): 1500, ("D", 4): 1501}
    assert context_tokens(parents_on([1, 2, 3, 4]), tokens) == 800 + 1500 + 1500 + 1500
    assert context_tokens(parents_on([1]), tokens, cap=500) == 500
    assert context_tokens([], tokens) == 0
    assert context_tokens(parents_on([99]), tokens) == 0  # an unknown page adds nothing
    assert PARENTS_USED * PARENT_CAP_TOKENS == 7500  # the most a question can be handed


# --- the decision rule ----------------------------------------------------------------------------


def summary(all_recall, golden_recall):
    return {"all": {"recall": all_recall}, "golden": {"recall": golden_recall}}


def test_the_rule_needs_both_conditions() -> None:
    assert pilot_verdict(summary(0.870, 1.000))["proceed"] is True
    assert pilot_verdict(summary(0.865, 0.974))["proceed"] is True  # exactly on both lines
    assert pilot_verdict(summary(0.8649, 1.000))["proceed"] is False  # just under 0.865
    assert pilot_verdict(summary(0.900, 0.9739))["proceed"] is False  # golden just under 0.974
    assert pilot_verdict(summary(0.800, 0.990))["proceed"] is False


def test_one_lost_golden_page_is_allowed_and_two_are_not() -> None:
    one_lost = 38 / 39  # one single-page question missed: 0.9744
    two_lost = 37 / 39  # 0.9487
    assert pilot_verdict(summary(0.9, one_lost))["golden_kept"] is True
    assert pilot_verdict(summary(0.9, two_lost))["golden_kept"] is False


def test_the_verdict_text_gives_the_numbers_and_the_decision() -> None:
    yes = format_pilot_verdict(pilot_verdict(summary(0.88, 1.0)))
    assert "recall@5 over all questions 0.880 (needs at least 0.865): yes" in yes
    assert "golden recall@5 1.000 (needs at least 0.974): yes" in yes
    assert yes.endswith("VERDICT: proceed to the full 197-question run (it needs your approval).")
    no = format_pilot_verdict(pilot_verdict(summary(0.84, 0.95)))
    assert ": no" in no
    assert no.endswith('VERDICT: "no gain, dropped": pypdf with fixed chunks is kept.')


# --- the dry run --------------------------------------------------------------------------------


def test_the_dry_run_is_free_and_prints_counts_context_sizes_cost_and_the_rule(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    paths = []
    for name in ("one", "two"):
        paths.append(
            write_pdf(
                tmp_path / f"{name}.pdf",
                [f"{name} page one has plenty of ordinary words in it"] * 2,
            )
        )
    docs = [CorpusDocument("ws", "one", paths[0]), CorpusDocument("ws", "two", paths[1])]
    q = question([1], document="one")
    monkeypatch.setattr(parent_child, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(parent_child, "BAKEOFF_DOCUMENTS", ["one", "two"])
    monkeypatch.setattr(parent_child, "load_datasets", lambda names: [q])

    assert main(["--cache-dir", str(tmp_path / "cache")]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing is embedded, stored or paid for" in out
    assert "TOTAL" in out and "the paid pilot would embed" in out and "cap $0.15" in out
    assert "It needs no database change." in out
    assert "context handed to the model per question: 5 pages" in out
    assert "children of 250 tokens" in out and "the 25 closest children are searched" in out
    assert "at least 0.865 and golden recall@5 is at least 0.974" in out
    assert "plenty of ordinary words" not in out  # counts only, never page text


def test_the_dry_run_never_touches_the_key_or_the_embedder(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    path = write_pdf(tmp_path / "one.pdf", ["one page with plenty of ordinary words in it"])
    docs = [CorpusDocument("ws", "one", path)]
    monkeypatch.setattr(parent_child, "load_corpus", lambda *a, **k: docs)
    monkeypatch.setattr(parent_child, "BAKEOFF_DOCUMENTS", ["one"])
    monkeypatch.setattr(parent_child, "load_datasets", lambda names: [])
    monkeypatch.setattr(parent_child, "get_settings", lambda: pytest.fail("no key in a dry run"))
    monkeypatch.setattr(parent_child, "OpenAIEmbedder", lambda key: pytest.fail("no embedding"))
    monkeypatch.setattr(parent_child, "ingest", lambda *a, **k: pytest.fail("nothing is stored"))
    assert main(["--cache-dir", str(tmp_path / "cache")]) == 0
    assert "DRY RUN" in capsys.readouterr().out


# --- the paid pilot: its safeguards and its small pure parts --------------------------------------


def test_the_paid_pilot_needs_a_key_and_runs_only_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from types import SimpleNamespace

    from pydantic import SecretStr

    monkeypatch.setattr(parent_child, "get_settings", lambda: SimpleNamespace(openai_api_key=None))
    assert main(["--yes"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().out

    done = tmp_path / "parent_child.json"
    done.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(parent_child, "PILOT_FILE", done)
    monkeypatch.setattr(
        parent_child, "get_settings", lambda: SimpleNamespace(openai_api_key=SecretStr("sk-x"))
    )
    assert main(["--yes"]) == 2
    out = capsys.readouterr().out
    assert "already been run" in out and "--rerun" in out


def test_a_bad_cost_cap_is_refused() -> None:
    with pytest.raises(SystemExit):
        main(["--yes", "--max-cost-usd", "0"])


def test_the_default_cost_cap_is_fifteen_cents() -> None:
    assert parent_child.DEFAULT_MAX_COST_USD == 0.15


def test_the_95th_percentile_uses_the_nearest_rank() -> None:
    from eval.experiments.parent_child import percentile

    values = list(range(1, 101))  # 1 to 100
    assert percentile(values, 0.95) == 95
    assert percentile([5, 1, 3], 0.95) == 5  # unsorted input, the largest of three
    assert percentile([7], 0.95) == 7 and percentile([], 0.95) == 0.0


def test_context_stats_give_mean_95th_percentile_and_largest() -> None:
    from eval.experiments.parent_child import context_stats

    stats = context_stats([1000] * 19 + [3000])
    assert stats == {"questions": 20, "mean": 1100.0, "p95": 1000, "largest": 3000}
    assert context_stats([])["questions"] == 0


def test_differences_list_only_questions_where_the_arms_disagree_and_who_won() -> None:
    from eval.experiments.parent_child import differences

    def row(id, recall):
        return {"id": id, "document": "D", "dataset": "golden", "table": False, "recall": recall}

    parent = [row("a", 1.0), row("b", 0.5), row("c", 0.0), row("d", 1.0)]
    fixed = [row("a", 1.0), row("b", 1.0), row("c", 0.5), row("d", 0.0)]
    result = differences(parent, fixed)
    assert [(d["id"], d["winner"]) for d in result] == [
        ("b", "fixed"), ("c", "fixed"), ("d", "parent/child")]  # fmt: skip
    assert result[2]["fixed_recall"] == 0.0 and result[2]["parent_child_recall"] == 1.0


def test_the_pilot_uses_the_children_chunker_in_its_own_workspaces() -> None:
    import inspect

    from eval.bakeoff import workspace_name

    source = inspect.getsource(parent_child.run_pilot)
    assert "chunker=chunk_children" in source
    assert workspace_name(parent_child.PILOT_LABEL, "golden") == "bakeoff-pypdf-children-golden"
