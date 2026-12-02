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
