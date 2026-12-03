"""Tests for the judge calibration tool. Nothing here calls OpenAI or touches a database."""

import json
import random
import re
from pathlib import Path

import pytest

from eval import calibrate
from eval.calibrate import (
    GROUP_QUOTAS,
    PASS_CORRECT,
    PASS_SUPPORTED,
    SAMPLE_SIZE,
    SEED,
    JudgedAnswer,
    PageItem,
    build_page,
    cohen_kappa,
    draw_sample,
    judged_answers,
    labels_document,
    measure_agreement,
    parse_marks,
    prepare,
    report,
)
from eval.judge import JudgeCache, JudgeVerdict, cache_key, faithfulness_cache_key

# The draw as pre-registered in eval/ablation.md, written out here rather than read from the tool.
REGISTERED_QUOTAS = {
    "correct_supported": 14,
    "correct_unsupported": 14,
    "wrong_supported": 11,
    "wrong_unsupported": 11,
}
GROUPS = list(REGISTERED_QUOTAS)
# Row 1's group sizes: 64 correct and supported, 28 correct but unsupported,
# 13 wrong but supported, 14 wrong and unsupported.
ROW1_SIZES = {
    "correct_supported": 64,
    "correct_unsupported": 28,
    "wrong_supported": 13,
    "wrong_unsupported": 14,
}
VERDICTS = {
    "correct_supported": (True, True),
    "correct_unsupported": (True, False),
    "wrong_supported": (False, True),
    "wrong_unsupported": (False, False),
}
MODEL, EFFORT = "fake-judge", "none"


# --- fakes -----------------------------------------------------------------------------------


def fake_run(sizes: dict[str, int] = ROW1_SIZES, abstained: int = 3) -> dict:
    """A run file shaped like row 1's, with made-up text and distinctive judge reasons."""
    results = []
    n = 0
    for group, size in sizes.items():
        correct, faithful = VERDICTS[group]
        for _ in range(size):
            n += 1
            qid = f"q-{n:03d}"
            results.append(
                {
                    "id": qid,
                    "dataset": "golden" if n % 2 else "financebench",
                    "is_unanswerable": False,
                    "judged": True,
                    "abstained": False,
                    "answer_text": f"Model answer {qid}.",
                    # Ranks deliberately out of order: the page must show them in rank order.
                    "retrieved": [
                        {"chunk_id": n * 10 + r, "rank": r, "document": "D", "pages": [1]}
                        for r in (3, 1, 5, 2, 4)
                    ],
                    "correct": correct,
                    "judge_reason": f"JUDGE-REASON-{qid}",
                    "faithful": faithful,
                    "faithfulness_reason": f"FAITH-REASON-{qid}",
                }
            )
    for _ in range(abstained):  # "I don't know" answers are never judged
        n += 1
        results.append(
            {
                "id": f"q-{n:03d}",
                "dataset": "financebench",
                "is_unanswerable": False,
                "judged": False,
                "abstained": True,
                "answer_text": "I don't know.",
                "retrieved": [],
                "correct": False,
                "judge_reason": None,
                "faithful": None,
                "faithfulness_reason": None,
            }
        )
    return {"run": {"judge": {"model": MODEL, "reasoning_effort": EFFORT}}, "results": results}


def fake_questions(run: dict) -> dict[str, tuple[str, str]]:
    return {r["id"]: (f"Question {r['id']}?", f"Reference {r['id']}.") for r in run["results"]}


def passage_text(chunk_id: int) -> str:
    return f"Passage text {chunk_id}."


def fake_fetch(chunk_ids, workspaces):
    """Stands in for the read-only database read: every chunk sits in its expected workspace."""
    return {c: (workspaces[c], passage_text(c)) for c in chunk_ids}


def filled_cache(tmp_path: Path, run: dict) -> JudgeCache:
    """A judge cache holding exactly the verdicts of the fake run, keyed as the judge keys them."""
    cache = JudgeCache(tmp_path / "judge_cache.jsonl")
    questions = fake_questions(run)
    for r in run["results"]:
        if not r["judged"]:
            continue
        question, reference = questions[r["id"]]
        cache.put(
            cache_key(MODEL, EFFORT, question, reference, r["answer_text"]),
            JudgeVerdict(correct=r["correct"], reason=r["judge_reason"]),
        )
        ordered = sorted(r["retrieved"], key=lambda c: c["rank"])
        cache.put(
            faithfulness_cache_key(
                MODEL, EFFORT, [passage_text(c["chunk_id"]) for c in ordered], r["answer_text"]
            ),
            JudgeVerdict(correct=r["faithful"], reason=r["faithfulness_reason"]),
        )
    return cache


def run_prepare(tmp_path: Path, run: dict | None = None) -> tuple[dict, Path]:
    run = run or fake_run()
    out = tmp_path / "calibration"
    prepare(
        run,
        run_file_name="row1.json",
        questions=fake_questions(run),
        fetch_texts=fake_fetch,
        cache=filled_cache(tmp_path, run),
        out_dir=out,
    )
    return run, out


def groups_of(run: dict) -> dict[str, str]:
    return {a.id: a.group for a in judged_answers(run)}


# --- the pre-registered numbers ------------------------------------------------------------


def test_the_pre_registered_numbers_are_unchanged():
    assert SEED == 20261201
    assert GROUP_QUOTAS == REGISTERED_QUOTAS
    assert SAMPLE_SIZE == sum(GROUP_QUOTAS.values()) == 50
    assert (PASS_CORRECT, PASS_SUPPORTED) == (43, 40)
    assert calibrate.BOOTSTRAP_RESAMPLES == 10_000


# --- reading the run -------------------------------------------------------------------------


def test_judged_answers_skips_unjudged_answers_and_orders_passages_by_rank():
    answers = judged_answers(fake_run())
    assert len(answers) == 119
    first = answers[0]
    assert first.chunk_ids == (11, 12, 13, 14, 15)
    assert first.group == "correct_supported"


def test_a_judged_answer_without_a_faithfulness_verdict_is_an_error():
    run = fake_run()
    run["results"][0]["faithful"] = None
    with pytest.raises(ValueError, match="no verdict"):
        judged_answers(run)


# --- the draw --------------------------------------------------------------------------------


def test_the_draw_takes_the_pre_registered_count_from_each_group():
    run = fake_run()
    sample = draw_sample(judged_answers(run))
    groups = groups_of(run)
    assert len(sample) == len(set(sample)) == 50
    counts = {g: sum(1 for i in sample if groups[i] == g) for g in GROUPS}
    assert counts == REGISTERED_QUOTAS


def test_the_draw_is_fixed_by_the_seed():
    answers = judged_answers(fake_run())
    assert draw_sample(answers) == draw_sample(answers)
    assert draw_sample(answers, seed=SEED) == draw_sample(list(reversed(answers)), seed=SEED)
    assert draw_sample(answers, seed=SEED) != draw_sample(answers, seed=SEED + 1)


def test_the_draw_matches_an_independent_reading_of_the_rule():
    """Seed 20261201: draw each group's quota from its sorted ids in the order of the groups,
    then shuffle the sorted 50 with a fresh generator on the same seed."""
    answers = judged_answers(fake_run())
    rng = random.Random(20261201)
    drawn = []
    for group, quota in REGISTERED_QUOTAS.items():
        drawn += rng.sample(sorted(a.id for a in answers if a.group == group), quota)
    expected = sorted(drawn)
    random.Random(20261201).shuffle(expected)
    assert draw_sample(answers) == expected


def test_the_page_order_does_not_follow_the_groups():
    run = fake_run()
    sample = draw_sample(judged_answers(run))
    groups = [groups_of(run)[i] for i in sample]
    # Grouped in sequence there would be only 3 changes of group from one answer to the next.
    changes = sum(1 for a, b in zip(groups, groups[1:], strict=False) if a != b)
    assert changes >= 20
    assert sample != sorted(sample)


def test_the_draw_stops_when_a_group_is_too_small():
    sizes = dict(ROW1_SIZES, wrong_supported=10)
    with pytest.raises(ValueError, match="wrong_supported"):
        draw_sample(judged_answers(fake_run(sizes)))


def test_the_draw_refuses_duplicate_question_ids():
    answers = judged_answers(fake_run())
    with pytest.raises(ValueError, match="duplicate"):
        draw_sample([*answers, answers[0]])


# --- the labelling page ----------------------------------------------------------------------


def test_page_item_has_no_field_for_a_verdict():
    assert set(PageItem.__dataclass_fields__) == {
        "id",
        "question",
        "reference",
        "answer",
        "passages",
    }


def test_the_page_holds_no_verdict_reason_or_group_in_any_form(tmp_path):
    run, out = run_prepare(tmp_path)
    page = (out / calibrate.PAGE_NAME).read_text(encoding="utf-8")
    sample = json.loads((out / calibrate.SAMPLE_NAME).read_text(encoding="utf-8"))["question_ids"]
    forbidden = [*GROUPS, "judge_correct", "judge_supported", "faithful", "judge_reason"]
    for r in run["results"]:
        if r["judge_reason"]:
            forbidden += [r["judge_reason"], r["faithfulness_reason"]]
    for text in forbidden:
        assert text not in page, f"{text!r} leaked into the page"
    # The embedded data holds only what a labeller may see, in the page order.
    data = calibrate.read_page_data(page)
    assert [item["id"] for item in data["items"]] == sample
    for item in data["items"]:
        assert set(item) == {"id", "question", "reference", "answer", "passages"}
    # The verdicts are written, but to their own file.
    verdicts = json.loads((out / calibrate.VERDICTS_NAME).read_text(encoding="utf-8"))
    assert [v["id"] for v in verdicts["items"]] == sample
    assert {v["group"] for v in verdicts["items"]} == set(GROUPS)


def test_the_page_shows_the_texts_with_passages_in_rank_order(tmp_path):
    run, out = run_prepare(tmp_path)
    data = calibrate.read_page_data((out / calibrate.PAGE_NAME).read_text(encoding="utf-8"))
    item = data["items"][0]
    n = int(item["id"].split("-")[1])
    assert item["question"] == f"Question {item['id']}?"
    assert item["reference"] == f"Reference {item['id']}."
    assert item["answer"] == f"Model answer {item['id']}."
    assert item["passages"] == [passage_text(n * 10 + r) for r in (1, 2, 3, 4, 5)]


def test_the_page_works_offline_and_never_renders_text_as_html():
    page = build_page([PageItem("q-1", "Q?", "R.", "A.", ("P1",))], sample_key="k")
    assert not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", page, re.IGNORECASE)
    assert "<link" not in page and "@import" not in page and "fetch(" not in page
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page
    assert "document.write" not in page and "eval(" not in page
    for feature in ("localStorage", "Blob", "download", "Back", "Next"):
        assert feature in page


def test_untrusted_text_cannot_break_out_of_the_page_data():
    hostile = "</script><script>alert(1)</script><!--"
    page = build_page([PageItem("q-1", hostile, hostile, hostile, (hostile,))], sample_key="k")
    assert hostile not in page
    assert page.count("</script>") == 2  # the data block's and the code block's own
    data = calibrate.read_page_data(page)
    assert data["items"][0]["question"] == hostile  # the text itself survives intact


def test_the_page_carries_the_labelling_guide():
    page = build_page([PageItem("q-1", "Q?", "R.", "A.", ("P1",))], sample_key="k")
    for line in calibrate.GUIDE_PARAGRAPHS:
        assert line in page


def test_prepare_stops_if_a_passage_differs_from_what_the_judge_saw(tmp_path):
    run = fake_run()

    def changed_fetch(chunk_ids, workspaces):
        texts = fake_fetch(chunk_ids, workspaces)
        first = min(texts)
        texts[first] = (texts[first][0], "Different text.")
        return texts

    with pytest.raises(ValueError, match="not the text the judge saw"):
        prepare(
            run,
            run_file_name="row1.json",
            questions=fake_questions(run),
            fetch_texts=changed_fetch,
            cache=filled_cache(tmp_path, run),
            out_dir=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_prepare_stops_if_a_passage_is_missing_or_in_another_workspace(tmp_path):
    run = fake_run()

    def missing(chunk_ids, workspaces):
        texts = fake_fetch(chunk_ids, workspaces)
        texts.pop(min(texts))
        return texts

    def elsewhere(chunk_ids, workspaces):
        texts = fake_fetch(chunk_ids, workspaces)
        texts[min(texts)] = ("another-workspace", texts[min(texts)][1])
        return texts

    for fetch in (missing, elsewhere):
        with pytest.raises(ValueError, match="passage"):
            prepare(
                run,
                run_file_name="row1.json",
                questions=fake_questions(run),
                fetch_texts=fetch,
                cache=filled_cache(tmp_path, run),
                out_dir=tmp_path / "out",
            )


def test_prepare_stops_if_the_run_verdict_disagrees_with_the_judge_cache(tmp_path):
    run = fake_run()
    cache = filled_cache(tmp_path, run)
    drawn = draw_sample(judged_answers(run))[0]
    r = next(x for x in run["results"] if x["id"] == drawn)
    question, reference = fake_questions(run)[drawn]
    key = cache_key(MODEL, EFFORT, question, reference, r["answer_text"])
    cache.put(key, JudgeVerdict(correct=not r["correct"], reason=""))
    with pytest.raises(ValueError, match="judge cache"):
        prepare(
            run,
            run_file_name="row1.json",
            questions=fake_questions(run),
            fetch_texts=fake_fetch,
            cache=cache,
            out_dir=tmp_path / "out",
        )


# --- importing the marks ---------------------------------------------------------------------


def marks_file(sample: list[str], **override) -> dict:
    marks = [{"id": i, "correct": True, "supported": False, "reason": "number"} for i in sample]
    return {"format": calibrate.MARKS_FORMAT, "marks": marks, **override}


def test_marks_become_labels_with_ids_marks_and_reasons_only():
    sample = [f"q-{n:03d}" for n in range(1, 51)]
    raw = marks_file(list(reversed(sample)))
    labels = labels_document(parse_marks(raw, sample))
    assert labels["version"] == "v0" and labels["seed"] == SEED
    assert [x["id"] for x in labels["labels"]] == sample  # put back in page order
    for x in labels["labels"]:
        assert set(x) == {"id", "correct", "supported", "reason"}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.pop(), "not fully marked"),
        (lambda m: m.append(dict(m[0])), "twice"),
        (lambda m: m[0].update(id="q-999"), "not in the sample"),
        (lambda m: m[0].update(correct=None), "yes or no"),
        (lambda m: m[0].update(supported="yes"), "yes or no"),
        (lambda m: m[0].update(reason="two words"), "one word"),
        (lambda m: m[0].update(note="extra text"), "unexpected"),
    ],
)
def test_bad_marks_are_refused(change, message):
    sample = [f"q-{n:03d}" for n in range(1, 51)]
    raw = marks_file(sample)
    change(raw["marks"])
    with pytest.raises(ValueError, match=message):
        parse_marks(raw, sample)


def test_a_file_that_is_not_from_the_page_is_refused():
    with pytest.raises(ValueError, match="labelling page"):
        parse_marks({"marks": []}, ["q-001"])


def test_an_empty_reason_is_allowed():
    sample = ["q-001"]
    raw = {
        "format": calibrate.MARKS_FORMAT,
        "marks": [{"id": "q-001", "correct": False, "supported": True, "reason": ""}],
    }
    assert parse_marks(raw, sample)[0]["reason"] == ""


# --- the agreement report --------------------------------------------------------------------


def test_cohen_kappa_on_known_values():
    assert cohen_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    # Observed 0.75; chance 0.5 x 0.25 + 0.5 x 0.75 = 0.5; kappa (0.75 - 0.5) / 0.5 = 0.5.
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(
        0.5
    )
    assert cohen_kappa([True, True], [True, True]) is None  # chance agreement is 1: undefined


def agreement_case(n_agree: int):
    ids = [f"q-{n:03d}" for n in range(1, 51)]
    judge = {i: n % 2 == 0 for n, i in enumerate(ids)}
    human = {i: judge[i] if n < n_agree else not judge[i] for n, i in enumerate(ids)}
    groups = {i: GROUPS[n % 4] for n, i in enumerate(ids)}
    return human, judge, groups


@pytest.mark.parametrize(
    "agree, mark, passed", [(43, 43, True), (42, 43, False), (40, 40, True), (39, 40, False)]
)
def test_the_pass_marks_are_applied_exactly(agree, mark, passed):
    human, judge, groups = agreement_case(agree)
    result = measure_agreement(human, judge, groups, pass_mark=mark)
    assert result["agree"] == agree and result["n"] == 50
    assert result["passed"] is passed


def test_agreement_reports_groups_kappa_and_a_fixed_bootstrap_interval():
    human, judge, groups = agreement_case(45)
    result = measure_agreement(human, judge, groups, pass_mark=43)
    assert sum(g["n"] for g in result["by_group"].values()) == 50
    assert sum(g["agree"] for g in result["by_group"].values()) == 45
    low, high = result["interval"]
    assert 0 <= low <= 45 / 50 <= high <= 1
    assert measure_agreement(human, judge, groups, pass_mark=43)["interval"] == [low, high]
    assert result["kappa"] is not None


def test_agreement_needs_the_same_questions_on_both_sides():
    human, judge, groups = agreement_case(45)
    human.pop("q-001")
    with pytest.raises(ValueError, match="same questions"):
        measure_agreement(human, judge, groups, pass_mark=43)


def test_report_passes_only_when_both_measures_pass():
    ids = [f"q-{n:03d}" for n in range(1, 51)]
    verdicts = {
        "items": [
            {
                "id": i,
                "group": GROUPS[n % 4],
                "judge_correct": n % 2 == 0,
                "judge_supported": n % 3 == 0,
            }
            for n, i in enumerate(ids)
        ]
    }
    v = {x["id"]: x for x in verdicts["items"]}

    def labels(flip_correct: int, flip_supported: int) -> dict:
        return {
            "version": "v0",
            "seed": SEED,
            "labels": [
                {
                    "id": i,
                    "correct": v[i]["judge_correct"] ^ (n < flip_correct),
                    "supported": v[i]["judge_supported"] ^ (n < flip_supported),
                    "reason": "",
                }
                for n, i in enumerate(ids)
            ],
        }

    assert report(labels(7, 10), verdicts)["passed"] is True  # 43 and 40
    assert report(labels(8, 10), verdicts)["passed"] is False  # 42 and 40
    assert report(labels(7, 11), verdicts)["passed"] is False  # 43 and 39


# --- the command line ------------------------------------------------------------------------


def test_import_marks_and_report_from_the_command_line(tmp_path, capsys):
    run, out = run_prepare(tmp_path)
    sample = json.loads((out / calibrate.SAMPLE_NAME).read_text(encoding="utf-8"))["question_ids"]
    verdicts = json.loads((out / calibrate.VERDICTS_NAME).read_text(encoding="utf-8"))
    v = {x["id"]: x for x in verdicts["items"]}
    raw = {
        "format": calibrate.MARKS_FORMAT,
        "marks": [
            {
                "id": i,
                "correct": v[i]["judge_correct"],
                "supported": v[i]["judge_supported"],
                "reason": "ok",
            }
            for i in sample
        ],
    }
    marks_path = tmp_path / "marks.json"
    marks_path.write_text(json.dumps(raw), encoding="utf-8")
    labels_path = tmp_path / "judge_labels_v0.json"

    code = calibrate.main(
        [
            "import-marks",
            str(marks_path),
            "--sample",
            str(out / calibrate.SAMPLE_NAME),
            "--out",
            str(labels_path),
        ]
    )
    assert code == 0
    text = labels_path.read_text(encoding="utf-8")
    assert "Question" not in text and "Reference" not in text and "Model answer" not in text
    assert "Passage" not in text and "REASON" not in text
    for group in GROUPS:
        assert group not in text

    # A second import does not overwrite the committed labels.
    assert (
        calibrate.main(
            [
                "import-marks",
                str(marks_path),
                "--sample",
                str(out / calibrate.SAMPLE_NAME),
                "--out",
                str(labels_path),
            ]
        )
        == 1
    )

    code = calibrate.main(
        [
            "report",
            "--labels",
            str(labels_path),
            "--verdicts",
            str(out / calibrate.VERDICTS_NAME),
            "--out",
            str(out / "report.json"),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "PASS" in printed and "50 of 50" in printed
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["passed"] is True


def test_judged_answer_group_names():
    a = JudgedAnswer("q", "golden", "A.", (1,), judge_correct=False, judge_supported=True)
    assert a.group == "wrong_supported"


# --- the demo page ---------------------------------------------------------------------------


def code_block(page: str) -> str:
    """The page's own code: everything after the data block."""
    return page.split('<script id="page-data"', 1)[1].split("</script>", 1)[1]


def test_the_demo_uses_the_same_page_code_with_a_demo_banner(tmp_path):
    calibrate.write_demo(tmp_path)
    demo = (tmp_path / calibrate.DEMO_PAGE_NAME).read_text(encoding="utf-8")
    real = build_page([PageItem("q-1", "Q?", "R.", "A.", ("P1",))], sample_key="k")
    assert code_block(demo) == code_block(real)
    assert demo.count("DEMO") >= 2 and "DEMO" not in real  # in the title and the banner
    assert real.count('class="demo"') == 0
    data = calibrate.read_page_data(demo)
    assert data["marksFormat"] == calibrate.DEMO_MARKS_FORMAT
    assert data["key"].startswith("demo-")  # its own place in the browser's storage
    assert [x["id"] for x in data["items"]] == [f"demo-{n}" for n in range(1, 6)]
    for item in data["items"]:
        assert item["question"].startswith("(Demo) ")
        assert len(item["passages"]) == 5
        assert all(p.startswith("(Demo) ") for p in item["passages"])


def test_the_demo_page_holds_no_verdicts_and_its_verdicts_file_covers_every_group(tmp_path):
    calibrate.write_demo(tmp_path)
    page = (tmp_path / calibrate.DEMO_PAGE_NAME).read_text(encoding="utf-8")
    for text in [*GROUPS, "judge_correct", "judge_supported", "faithful"]:
        assert text not in page
    verdicts = json.loads((tmp_path / calibrate.DEMO_VERDICTS_NAME).read_text(encoding="utf-8"))
    assert {v["group"] for v in verdicts["items"]} == set(GROUPS)
    sample = json.loads((tmp_path / calibrate.DEMO_SAMPLE_NAME).read_text(encoding="utf-8"))
    assert sample["question_ids"] == [v["id"] for v in verdicts["items"]]


def demo_marks(sample: list[str]) -> dict:
    return {
        "format": calibrate.DEMO_MARKS_FORMAT,
        "marks": [{"id": i, "correct": True, "supported": True, "reason": "demo"} for i in sample],
    }


def test_the_demo_runs_end_to_end_without_touching_the_real_labels(tmp_path, capsys):
    real_before = calibrate.LABELS_FILE.read_bytes() if calibrate.LABELS_FILE.exists() else None
    assert calibrate.main(["demo", "--out-dir", str(tmp_path)]) == 0
    sample_path = tmp_path / calibrate.DEMO_SAMPLE_NAME
    sample = json.loads(sample_path.read_text(encoding="utf-8"))["question_ids"]
    marks_path = tmp_path / "judge_marks_v0.json"  # the name the page downloads
    marks_path.write_text(json.dumps(demo_marks(sample)), encoding="utf-8")
    labels_path = tmp_path / calibrate.DEMO_LABELS_NAME

    args = ["import-marks", str(marks_path), "--demo", "--sample", str(sample_path)]
    assert calibrate.main([*args, "--out", str(labels_path)]) == 0
    assert (
        calibrate.main(
            [
                "report",
                "--demo",
                "--labels",
                str(labels_path),
                "--verdicts",
                str(tmp_path / calibrate.DEMO_VERDICTS_NAME),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "no pass mark (demo)" in printed and "Demo: no pass or fail." in printed
    assert "PASS" not in printed and "FAIL" not in printed
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["passed"] is None
    after = calibrate.LABELS_FILE.read_bytes() if calibrate.LABELS_FILE.exists() else None
    assert after == real_before


def test_demo_labels_are_never_written_to_the_real_labels_file(tmp_path):
    real_before = calibrate.LABELS_FILE.read_bytes() if calibrate.LABELS_FILE.exists() else None
    calibrate.write_demo(tmp_path)
    sample_path = tmp_path / calibrate.DEMO_SAMPLE_NAME
    sample = json.loads(sample_path.read_text(encoding="utf-8"))["question_ids"]
    marks_path = tmp_path / "marks.json"
    marks_path.write_text(json.dumps(demo_marks(sample)), encoding="utf-8")
    args = ["import-marks", str(marks_path), "--demo", "--sample", str(sample_path), "--out"]
    # The real path itself, and any file with its name.
    assert calibrate.main([*args, str(calibrate.LABELS_FILE)]) == 1
    copy = tmp_path / calibrate.LABELS_FILE.name
    assert calibrate.main([*args, str(copy)]) == 1
    assert not copy.exists()
    after = calibrate.LABELS_FILE.read_bytes() if calibrate.LABELS_FILE.exists() else None
    assert after == real_before


def test_demo_and_real_marks_are_never_taken_for_each_other():
    demo_sample = [f"demo-{n}" for n in range(1, 6)]
    real_sample = [f"q-{n:03d}" for n in range(1, 51)]
    with pytest.raises(ValueError, match="labelling page"):
        parse_marks(demo_marks(demo_sample) | {"format": calibrate.DEMO_MARKS_FORMAT}, real_sample)
    with pytest.raises(ValueError, match="demo page"):
        parse_marks(marks_file(real_sample) | {}, demo_sample, demo=True)
    with pytest.raises(ValueError, match="does not match --demo"):
        parse_marks(demo_marks(demo_sample), demo_sample)  # demo ids without --demo
    with pytest.raises(ValueError, match="does not match --demo"):
        parse_marks(marks_file(real_sample), real_sample, demo=True)


def test_the_report_refuses_demo_labels_without_demo(tmp_path):
    calibrate.write_demo(tmp_path)
    verdicts = json.loads((tmp_path / calibrate.DEMO_VERDICTS_NAME).read_text(encoding="utf-8"))
    labels = labels_document(
        [
            {"id": v["id"], "correct": True, "supported": True, "reason": ""}
            for v in verdicts["items"]
        ]
    )
    assert report(labels, verdicts, demo=True)["passed"] is None
    with pytest.raises(ValueError):
        report(labels, verdicts)  # 5 answers, not the 50


# --- the judge fix: prompts v2 and f2 ----------------------------------------------------------

from eval.judge import (  # noqa: E402
    SYSTEM_PROMPT_V2,
    JudgeUsage,
)


class FakeLLM:
    """Stands in for the model: records every user message, bills 1,000 input and 50 output
    tokens per call ($0.000125 at gpt-6-luna's prices), and can fail on a given call."""

    def __init__(self, correct: bool = True, supported: bool = True, fail_on: int | None = None):
        self.correct, self.supported, self.fail_on = correct, supported, fail_on
        self.users: list[str] = []
        self.factories = 0

    def factory(self, usage: JudgeUsage):
        self.factories += 1

        def invoke(system: str, user: str) -> JudgeVerdict:
            if self.fail_on is not None and len(self.users) + 1 == self.fail_on:
                usage.input_tokens += 1000  # billed, then failed
                raise calibrate.JudgeError("model call failed: Timeout")
            self.users.append(user)
            usage.input_tokens += 1000
            usage.output_tokens += 50
            verdict = self.correct if system == SYSTEM_PROMPT_V2 else self.supported
            return JudgeVerdict(correct=verdict, reason="fake")

        return invoke


def fix_context(tmp_path: Path, run: dict | None = None, label_yes: bool = True):
    """A context like the real one: 50 drawn answers with the judge's groups and the labels."""
    run = run or fake_run()
    answers = judged_answers(run)
    sample = draw_sample(answers)
    by_id = {a.id: a for a in answers}
    old = {
        i: {
            "id": i,
            "group": by_id[i].group,
            "judge_correct": by_id[i].judge_correct,
            "judge_supported": by_id[i].judge_supported,
        }
        for i in sample
    }
    labels = {
        i: {"id": i, "correct": label_yes, "supported": label_yes, "reason": ""} for i in sample
    }
    _, held = calibrate.split_labelled({i: v["group"] for i, v in old.items()})
    return calibrate.FixContext(
        run=run,
        labels=labels,
        old=old,
        questions=fake_questions(run),
        fetch_texts=fake_fetch,
        cache=filled_cache(tmp_path, run),
        out_dir=tmp_path / "calibration",
        expected_held_out=held,
    )


def test_the_split_takes_five_per_group_with_the_seed():
    groups = {f"q-{n:02d}": GROUPS[n % 4] for n in range(50)}
    design, held = calibrate.split_labelled(groups)
    assert len(held) == 20 and len(design) == 30 and not set(held) & set(design)
    assert {g: sum(groups[i] == g for i in held) for g in GROUPS} == dict.fromkeys(GROUPS, 5)
    rng = random.Random(20261201)
    expected = []
    for g in GROUPS:
        expected += rng.sample(sorted(i for i in groups if groups[i] == g), 5)
    assert held == sorted(expected)
    assert calibrate.split_labelled(groups, seed=1)[1] != held


def test_the_registered_held_out_ids_are_the_ones_in_the_notes():
    notes = (Path(__file__).parents[1] / "eval" / "ablation.md").read_text(encoding="utf-8")
    block = notes.split("- Held out (20):", 1)[1].split("- Design (30):", 1)[0]
    assert tuple(re.findall(r"`([^`]+)`", block)) == calibrate.HELD_OUT_IDS
    assert (calibrate.FIX_CAP_USD, calibrate.FIX_PASS_MARK) == (2.00, 17)
    assert (calibrate.FIX_MODEL, calibrate.FIX_EFFORT) == ("gpt-6-luna", "none")


def test_the_abstain_reply_matches_the_answer_module():
    from src.generation.answer import ABSTAIN_REPLY

    assert calibrate.ABSTAIN_REPLY == ABSTAIN_REPLY


def test_a_split_that_differs_from_the_registered_one_stops(tmp_path):
    ctx = fix_context(tmp_path)
    ctx.expected_held_out = calibrate.HELD_OUT_IDS  # the real ids are not in the fake run
    with pytest.raises(ValueError, match="differs from the one registered"):
        ctx.split()


def test_the_dry_run_sends_nothing_and_counts_each_call_once(tmp_path):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    assert calibrate.run_fix_stage(ctx, "dry-run", yes=False, invoke_factory=llm.factory) == 0
    assert llm.factories == 0 and llm.users == []
    plan = calibrate.fix_dry_run(ctx)
    assert [(p["stage"], p["calls"], p["cached"]) for p in plan] == [
        ("design", 60, 0),
        ("held-out", 40, 0),
        ("rejudge", 138, 100),  # the 50 labelled answers were already counted
    ]
    assert all(p["input_tokens"] > 0 for p in plan)
    assert not (ctx.out_dir / calibrate.FIX_SPEND_NAME).exists()


def test_a_paid_stage_without_yes_only_prints_its_plan(tmp_path, capsys):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    assert calibrate.run_fix_stage(ctx, "held-out", yes=False, invoke_factory=llm.factory) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    assert llm.factories == 0 and not (ctx.out_dir / calibrate.FIX_LOCK_NAME).exists()


def test_design_held_out_and_rejudge_in_order(tmp_path, capsys):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    calibrate.run_fix_stage(ctx, "design", yes=True, invoke_factory=llm.factory)
    assert len(llm.users) == 60
    design = json.loads((ctx.out_dir / calibrate.FIX_DESIGN_NAME).read_text(encoding="utf-8"))
    assert design["decides"] is False and len(design["verdicts"]) == 30

    calibrate.run_fix_stage(ctx, "held-out", yes=True, invoke_factory=llm.factory)
    assert len(llm.users) == 100
    lock = calibrate.read_lock(ctx.out_dir)
    assert lock["status"] == "finished" and lock["passed"] is True  # all-yes labels, all-yes judge
    assert "Held-out test (pass mark 17 of 20 on both): PASS" in capsys.readouterr().out

    calibrate.run_fix_stage(ctx, "rejudge", yes=True, invoke_factory=llm.factory)
    assert len(llm.users) == 100 + 138  # the 50 labelled answers come from the cache
    out = json.loads((ctx.out_dir / calibrate.ROW1_REJUDGED_NAME).read_text(encoding="utf-8"))
    assert len(out["verdicts"]) == 119
    old, new = out["summary"]["old_judge"], out["summary"]["new_judge"]
    # The fake run: 64 / 28 / 13 / 14 by group, 3 "I don't know", 122 answerable.
    assert (old["correct"], old["cs"], old["u"], old["judged"]) == (92, 64, 42, 119)
    assert (new["correct"], new["cs"], new["u"], new["answerable"]) == (119, 119, 0, 122)
    ledger = json.loads((ctx.out_dir / calibrate.FIX_SPEND_NAME).read_text(encoding="utf-8"))
    assert [e["stage"] for e in ledger["entries"]] == ["design", "held-out", "rejudge"]
    assert calibrate.spent_so_far(ctx.out_dir) == pytest.approx(238 * 0.000125)


def test_i_dont_know_answers_are_never_sent(tmp_path):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    calibrate.run_fix_stage(ctx, "design", yes=True, invoke_factory=llm.factory)
    calibrate.run_fix_stage(ctx, "held-out", yes=True, invoke_factory=llm.factory)
    calibrate.run_fix_stage(ctx, "rejudge", yes=True, invoke_factory=llm.factory)
    assert llm.users and not any("I don't know." in u for u in llm.users)
    # An "I don't know" answer that is somehow marked as judged is refused before any call.
    item = PageItem("q-x", "Q?", "R.", "I don't know.", ("P",))
    judge = calibrate.RevisedJudge(
        "gpt-6-luna",
        "none",
        llm.factory(JudgeUsage()),
        JudgeUsage(),
        JudgeCache(tmp_path / "c.jsonl"),
        cap_usd=2.0,
    )
    before = len(llm.users)
    with pytest.raises(ValueError, match="never judged"):
        calibrate.judge_items([PageItem("q-y", "Q?", "R.", "Fine.", ("P",)), item], judge)
    assert len(llm.users) == before


def test_the_held_out_test_needs_the_design_stage_first(tmp_path):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    with pytest.raises(ValueError, match="design stage"):
        calibrate.fix_held_out(ctx, llm.factory)
    assert llm.users == [] and calibrate.read_lock(ctx.out_dir) is None


def test_the_held_out_test_runs_only_once(tmp_path):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    calibrate.fix_design(ctx, llm.factory)
    calibrate.fix_held_out(ctx, llm.factory)
    calls = len(llm.users)
    with pytest.raises(calibrate.HeldOutAlreadyRun):
        calibrate.fix_held_out(ctx, llm.factory)
    assert len(llm.users) == calls


def test_a_lock_alone_blocks_the_held_out_test(tmp_path):
    """Whatever the lock says, and even with no result file, the test is not run again."""
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    calibrate.fix_design(ctx, llm.factory)
    calls = len(llm.users)
    for status in ("started", "failed", "finished"):
        (ctx.out_dir / calibrate.FIX_LOCK_NAME).write_text(
            json.dumps({"status": status}), encoding="utf-8"
        )
        with pytest.raises(calibrate.HeldOutAlreadyRun):
            calibrate.fix_held_out(ctx, llm.factory)
    assert len(llm.users) == calls
    assert not (ctx.out_dir / calibrate.FIX_HELD_OUT_NAME).exists()


def test_a_failed_held_out_run_is_recorded_and_cannot_be_retried(tmp_path):
    ctx = fix_context(tmp_path)
    calibrate.fix_design(ctx, FakeLLM().factory)
    failing = FakeLLM(fail_on=3)
    with pytest.raises(calibrate.JudgeError):
        calibrate.fix_held_out(ctx, failing.factory)
    assert calibrate.read_lock(ctx.out_dir)["status"] == "failed"
    # The money of the failed run is recorded: 2 good calls and 1 billed failure.
    entry = json.loads((ctx.out_dir / calibrate.FIX_SPEND_NAME).read_text(encoding="utf-8"))[
        "entries"
    ][-1]
    assert (entry["stage"], entry["paid_calls"], entry["input_tokens"]) == ("held-out", 2, 3000)
    with pytest.raises(calibrate.HeldOutAlreadyRun):
        calibrate.fix_held_out(ctx, FakeLLM().factory)


@pytest.mark.parametrize(
    "lock",
    [
        None,
        {"status": "started"},
        {"status": "failed"},
        {"status": "finished", "passed": False},
        {"status": "finished", "passed": "yes"},
    ],
)
def test_row1_is_judged_again_only_after_a_passed_held_out_test(tmp_path, lock):
    ctx = fix_context(tmp_path)
    llm = FakeLLM()
    if lock is not None:
        ctx.out_dir.mkdir(parents=True)
        (ctx.out_dir / calibrate.FIX_LOCK_NAME).write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="only after the held-out test is recorded as passed"):
        calibrate.fix_rejudge(ctx, llm.factory)
    assert llm.users == []


def test_a_failing_held_out_result_is_recorded_as_failed(tmp_path):
    ctx = fix_context(tmp_path, label_yes=False)  # labels all "no", the fake judge all "yes"
    llm = FakeLLM()
    calibrate.fix_design(ctx, llm.factory)
    result = calibrate.fix_held_out(ctx, llm.factory)
    assert result["passed"] is False and calibrate.read_lock(ctx.out_dir)["passed"] is False
    a = result["agreement"]["faithfulness"]
    assert (a["agree_new_judge"], a["labeller_no"], a["new_judge_yes_on_labeller_no"]) == (
        0,
        20,
        20,
    )
    with pytest.raises(ValueError, match="recorded as passed"):
        calibrate.fix_rejudge(ctx, llm.factory)


def test_a_stage_that_could_pass_the_cap_does_not_start(tmp_path):
    ctx = fix_context(tmp_path)
    ctx.out_dir.mkdir(parents=True)
    ledger = {"cap_usd": 2.0, "entries": [{"stage": "design", "cost_usd": 1.99}]}
    (ctx.out_dir / calibrate.FIX_SPEND_NAME).write_text(json.dumps(ledger), encoding="utf-8")
    llm = FakeLLM()
    with pytest.raises(ValueError, match="cap"):
        calibrate.fix_design(ctx, llm.factory)
    assert llm.factories == 0


def test_the_cap_also_stops_paid_calls_midway(tmp_path, monkeypatch):
    """Even if the stage's estimate was too low, no call is made that could pass the cap."""
    ctx = fix_context(tmp_path)
    monkeypatch.setattr(calibrate, "check_fix_cap", lambda ctx, stage: {})
    ctx.out_dir.mkdir(parents=True)
    ledger = {"cap_usd": 2.0, "entries": [{"stage": "design", "cost_usd": 1.9994}]}
    (ctx.out_dir / calibrate.FIX_SPEND_NAME).write_text(json.dumps(ledger), encoding="utf-8")
    llm = FakeLLM()
    with pytest.raises(calibrate.JudgeError, match="cap"):
        calibrate.fix_design(ctx, llm.factory)
    assert 0 < len(llm.users) < 60
    assert calibrate.spent_so_far(ctx.out_dir) <= 2.0


def test_fix_agreement_counts_the_labellers_no_marks_turned_to_yes():
    ids = ["a", "b", "c", "d"]
    labels = {
        i: {"correct": c, "supported": c}
        for i, c in zip(ids, [False, False, True, False], strict=True)
    }
    old = {
        i: {"judge_correct": c, "judge_supported": c}
        for i, c in zip(ids, [False, True, True, False], strict=True)
    }
    new = {
        i: {"correct": c, "supported": c}
        for i, c in zip(ids, [True, True, True, False], strict=True)
    }
    a = calibrate.fix_agreement(ids, labels, old, new)["correctness"]
    assert a == {
        "n": 4,
        "agree_old_judge": 3,  # a, c, d
        "agree_new_judge": 2,  # c, d
        "labeller_no": 3,  # a, b, d
        "new_judge_yes_on_labeller_no": 2,  # a, b
        "of_which_old_judge_said_no": 1,  # a
    }


# --- re-judging row 1 after a failed calibration, by recorded decision ---------------------------

NOTES_WITH_DECISION = f"# Ablation table\n\n{calibrate.DECISION_HEADING}\n\nThe work continues.\n"
NOTES_WITHOUT_DECISION = "# Ablation table\n\nNothing decided yet.\n"


def failed_calibration(tmp_path):
    """Design and held-out stages run, with labels all "no" and a judge all "yes": a failed test."""
    ctx = fix_context(tmp_path, label_yes=False)
    llm = FakeLLM()
    calibrate.fix_design(ctx, llm.factory)
    calibrate.fix_held_out(ctx, llm.factory)
    assert calibrate.read_lock(ctx.out_dir)["passed"] is False
    return ctx, llm


def head(notes):
    return lambda: ("a" * 40, notes)


def test_after_a_failed_calibration_rejudge_still_refuses_without_the_flag(tmp_path):
    ctx, llm = failed_calibration(tmp_path)
    calls = len(llm.users)
    with pytest.raises(ValueError, match="recorded as passed"):
        calibrate.fix_rejudge(ctx, llm.factory, head_reader=head(NOTES_WITH_DECISION))
    assert len(llm.users) == calls
    assert not (ctx.out_dir / calibrate.FIX_OVERRIDE_NAME).exists()


def test_the_flag_needs_the_decision_committed(tmp_path):
    ctx, llm = failed_calibration(tmp_path)
    calls = len(llm.users)
    with pytest.raises(ValueError, match="not committed"):
        calibrate.fix_rejudge(
            ctx,
            llm.factory,
            accept_failed_calibration=True,
            head_reader=head(NOTES_WITHOUT_DECISION),
        )
    assert len(llm.users) == calls
    assert not (ctx.out_dir / calibrate.FIX_OVERRIDE_NAME).exists()


def test_the_flag_rejudges_records_the_override_and_leaves_the_lock_untouched(tmp_path):
    ctx, llm = failed_calibration(tmp_path)
    lock_path = ctx.out_dir / calibrate.FIX_LOCK_NAME
    lock_before = lock_path.read_bytes()
    calls = len(llm.users)
    result = calibrate.fix_rejudge(
        ctx, llm.factory, accept_failed_calibration=True, head_reader=head(NOTES_WITH_DECISION)
    )
    assert lock_path.read_bytes() == lock_before
    assert calibrate.read_lock(ctx.out_dir)["passed"] is False
    assert len(llm.users) == calls + 138 and len(result["verdicts"]) == 119
    assert result["held_out_passed"] is False
    record = json.loads((ctx.out_dir / calibrate.FIX_OVERRIDE_NAME).read_text(encoding="utf-8"))
    (entry,) = record["entries"]
    assert entry["commit"] == "a" * 40 and entry["at"] and entry["lock"]["passed"] is False
    assert entry["decision_heading"] == calibrate.DECISION_HEADING
    ledger = json.loads((ctx.out_dir / calibrate.FIX_SPEND_NAME).read_text(encoding="utf-8"))
    assert [e["stage"] for e in ledger["entries"]] == ["design", "held-out", "rejudge"]


@pytest.mark.parametrize(
    "edit",
    [
        {"passed": True},  # the lock says passed, the result file says failed
        {"correctness_agree": 20},  # a count changed
    ],
)
def test_an_edited_lock_is_refused(tmp_path, edit):
    ctx, llm = failed_calibration(tmp_path)
    lock_path = ctx.out_dir / calibrate.FIX_LOCK_NAME
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_path.write_text(json.dumps(lock | edit), encoding="utf-8")
    calls = len(llm.users)
    for flag in (False, True):
        with pytest.raises(ValueError, match="may have been edited|recorded as passed"):
            calibrate.fix_rejudge(
                ctx,
                llm.factory,
                accept_failed_calibration=flag,
                head_reader=head(NOTES_WITH_DECISION),
            )
    assert len(llm.users) == calls
    assert not (ctx.out_dir / calibrate.FIX_OVERRIDE_NAME).exists()


def test_a_lock_edited_to_passed_is_refused_even_without_the_flag(tmp_path):
    ctx, llm = failed_calibration(tmp_path)
    lock_path = ctx.out_dir / calibrate.FIX_LOCK_NAME
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_path.write_text(json.dumps(lock | {"passed": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="may have been edited"):
        calibrate.fix_rejudge(ctx, llm.factory)


def test_the_flag_does_not_lift_the_cap(tmp_path):
    ctx, llm = failed_calibration(tmp_path)
    ledger_path = ctx.out_dir / calibrate.FIX_SPEND_NAME
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["entries"].append({"stage": "other", "cost_usd": 1.99})
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    calls = len(llm.users)
    with pytest.raises(ValueError, match="cap"):
        calibrate.fix_rejudge(
            ctx, llm.factory, accept_failed_calibration=True, head_reader=head(NOTES_WITH_DECISION)
        )
    assert len(llm.users) == calls


def test_the_flag_is_only_for_the_rejudge_stage(tmp_path):
    ctx = fix_context(tmp_path)
    with pytest.raises(ValueError, match="only for the rejudge stage"):
        calibrate.run_fix_stage(
            ctx, "held-out", True, FakeLLM().factory, accept_failed_calibration=True
        )


def test_read_head_reads_the_committed_notes():
    commit, notes = calibrate.read_head()
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert notes.startswith("# Ablation table")


def test_the_decision_heading_is_written_in_the_notes():
    notes = (Path(__file__).parents[1] / "eval" / "ablation.md").read_text(encoding="utf-8")
    assert calibrate.DECISION_HEADING in notes
