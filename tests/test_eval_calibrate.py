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
from eval.judge import (
    JudgeCache,
    JudgeVerdict,
    cache_key,
    cache_key_v2,
    faithfulness_cache_key,
    faithfulness_cache_key_f2,
)

# The draw as pre-registered in eval/notes/answers.md, written out here rather than read from the
# tool.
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
    notes = (Path(__file__).parents[1] / "eval" / "notes" / "answers.md").read_text(
        encoding="utf-8"
    )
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

NOTES_WITH_DECISION = f"# Answers\n\n{calibrate.DECISION_HEADING}\n\nThe work continues.\n"
NOTES_WITHOUT_DECISION = "# Answers\n\nNothing decided yet.\n"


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
    assert notes.startswith("# Answers")


def test_the_decision_heading_is_written_in_the_notes():
    notes = (Path(__file__).parents[1] / "eval" / "notes" / "answers.md").read_text(
        encoding="utf-8"
    )
    assert calibrate.DECISION_HEADING in notes


# --- the hand check of row 10 --------------------------------------------------------------------

HAND_MODEL, HAND_EFFORT = calibrate.HAND_JUDGE_MODEL, calibrate.HAND_JUDGE_EFFORT
# Per question: row 1 (v2/f2 verdicts) and row 10, each "CS", "CU", "WS", "WU" or "IDK".
HAND_CASES = {
    "fb-q00": ("CS", "CS"),
    "fb-q01": ("CS", "CU"),  # differs: row 1 only
    "fb-q02": ("WS", "CS"),  # differs: row 10 only
    "fb-q03": ("CS", "WU"),  # differs: row 1 only
    "fb-q04": ("IDK", "IDK"),
    "fb-q05": ("CS", "WU"),  # differs: row 1 only
    "fb-q06": ("WU", "WU"),
    "fb-q07": ("CU", "WS"),
}
HAND_DIFFERING = ["fb-q01", "fb-q02", "fb-q03", "fb-q05"]
HAND_CHECKS = {
    "cs": True,
    "golden_correct": True,
    "unanswerable_refused": True,
    "parse_failures": True,
    "valid_citations": True,
}


def _hand_result(qid: str, case: str, row: str) -> dict:
    judged = case != "IDK"
    return {
        "id": qid,
        "dataset": "financebench",
        "is_unanswerable": False,
        "abstained": not judged,
        "judged": judged,
        # Row 1's score file holds its v1 verdicts: the opposite of v2/f2 here, so a test fails
        # if the hand check reads them.
        "correct": (case[0] != "C") if row == "row1" else (case[0] == "C") if judged else None,
        "faithful": (case[1] != "S") if row == "row1" else (case[1] == "S") if judged else None,
        "answer_text": f"Answer of {row} to {qid}." if judged else "I don't know.",
        "retrieved": [{"chunk_id": 100 * int(qid[-2:]) + k, "rank": k + 1} for k in range(5)],
        "judge_reason": f"SECRET-REASON-C-{row}-{qid}",
        "faithfulness_reason": f"SECRET-REASON-F-{row}-{qid}",
        "citations": [{"claim": f"SECRET-CLAIM-{qid}"}] if row == "row10" and judged else [],
    }


def hand_files(checks: dict | None = None) -> tuple[dict, dict, dict]:
    unanswerable = {
        "id": "fb-u",
        "dataset": "financebench",
        "is_unanswerable": True,
        "abstained": True,
        "judged": False,
        "answer_text": "I don't know.",
        "retrieved": [],
    }
    row1 = {"results": [_hand_result(q, c[0], "row1") for q, c in HAND_CASES.items()]}
    row1["results"].append(dict(unanswerable))
    row10 = {"results": [_hand_result(q, c[1], "row10") for q, c in HAND_CASES.items()]}
    row10["results"].append(dict(unanswerable))
    row10["diagnostics"] = {"row10": {"rule": {"checks": dict(checks or HAND_CHECKS)}}}
    rejudged = {
        "verdicts": {
            q: {
                "correct": c[0][0] == "C",
                "supported": c[0][1] == "S",
                "correct_reason": f"SECRET-REJUDGE-C-{q}",
                "supported_reason": f"SECRET-REJUDGE-F-{q}",
            }
            for q, c in HAND_CASES.items()
            if c[0] != "IDK"
        }
    }
    return row1, rejudged, row10


def hand_cache(tmp_path: Path, row1: dict, rejudged: dict, row10: dict) -> JudgeCache:
    """The revised judge's cache for both rows, keyed as the judge keys it (v2 and f2)."""
    cache = JudgeCache(tmp_path / "judge_cache.jsonl")
    questions = fake_questions({"results": row1["results"] + row10["results"]})
    for row, run in (("row1", row1), ("row10", row10)):
        for r in run["results"]:
            if not r["judged"]:
                continue
            if row == "row1":
                v = rejudged["verdicts"][r["id"]]
                correct, supported = v["correct"], v["supported"]
            else:
                correct, supported = r["correct"], r["faithful"]
            question, reference = questions[r["id"]]
            passages = [passage_text(c["chunk_id"]) for c in r["retrieved"]]
            cache.put(
                cache_key_v2(HAND_MODEL, HAND_EFFORT, question, reference, r["answer_text"]),
                JudgeVerdict(correct=correct, reason="r"),
            )
            cache.put(
                faithfulness_cache_key_f2(
                    HAND_MODEL, HAND_EFFORT, question, passages, r["answer_text"]
                ),
                JudgeVerdict(correct=supported, reason="r"),
            )
    return cache


def hand_prepare(tmp_path: Path, files=None, fetch=fake_fetch, cache=None) -> dict:
    row1, rejudged, row10 = files or hand_files()
    return calibrate.hand_prepare(
        row1,
        rejudged,
        row10,
        questions=fake_questions(row1),
        fetch_texts=fetch,
        cache=cache or hand_cache(tmp_path, row1, rejudged, row10),
        out_dir=tmp_path / "out",
    )


def test_the_hand_check_labels_only_the_questions_whose_status_differs():
    row1, rejudged, row10 = hand_files()
    answerable, rows = calibrate.hand_rows(row1, rejudged, row10)
    assert answerable == sorted(HAND_CASES)  # the unanswerable question is left out
    assert calibrate.differing_questions(answerable, rows) == HAND_DIFFERING
    order = calibrate.hand_order(HAND_DIFFERING, rows)
    assert sorted(order) == [
        ("fb-q01", "row1"),
        ("fb-q01", "row10"),
        ("fb-q02", "row1"),
        ("fb-q02", "row10"),
        ("fb-q03", "row1"),
        ("fb-q03", "row10"),
        ("fb-q05", "row1"),
        ("fb-q05", "row10"),
    ]
    assert order == calibrate.hand_order(HAND_DIFFERING, rows)  # the same every time


@pytest.mark.parametrize("seed", [calibrate.HAND_ORDER_SEED, *range(200)])
def test_every_build_has_exactly_6_and_6_in_each_half(seed):
    questions = [f"fb-{n:05d}" for n in range(12)]
    rows = {row: dict.fromkeys(questions) for row in calibrate.HAND_ROWS}
    order = calibrate.hand_order(questions, rows, seed=seed)
    first, second = order[:12], order[12:]
    for half in (first, second):
        assert sorted(q for q, _ in half) == questions  # each question once in each half
        assert [row for _, row in half].count("row1") == 6
        assert [row for _, row in half].count("row10") == 6
    for q, row in first:  # the two answers to a question are in opposite halves
        assert (q, "row10" if row == "row1" else "row1") in second
    assert calibrate.hand_balance_ok(order)


def test_the_page_order_uses_the_recorded_seed():
    assert calibrate.HAND_ORDER_SEED == 20261205
    questions = [f"fb-{n:05d}" for n in range(12)]
    rows = {row: dict.fromkeys(questions) for row in calibrate.HAND_ROWS}
    assert calibrate.hand_order(questions, rows) == calibrate.hand_order(
        questions, rows, seed=20261205
    )


def test_the_balance_check_refuses_an_uneven_order():
    questions = [f"fb-{n:05d}" for n in range(12)]
    uneven = [(q, "row1") for q in questions[:11]] + [(questions[11], "row10")]
    uneven += [(q, "row10") for q in questions[:11]] + [(questions[11], "row1")]
    assert not calibrate.hand_balance_ok(uneven)
    same_half = [(q, r) for q in questions[:6] for r in calibrate.HAND_ROWS]
    same_half += [(q, r) for q in questions[6:] for r in calibrate.HAND_ROWS]
    assert not calibrate.hand_balance_ok(same_half)


def test_a_question_without_both_answers_cannot_be_ordered():
    rows = {"row1": {"fb-a": 1, "fb-b": 1}, "row10": {"fb-a": 1}}
    with pytest.raises(ValueError, match="one row has no answer"):
        calibrate.hand_order(["fb-a", "fb-b"], rows)
    with pytest.raises(ValueError, match="split evenly"):
        calibrate.hand_order(["fb-a"], rows)


def test_hand_prepare_writes_a_page_that_holds_nothing_it_must_not(tmp_path):
    counts = hand_prepare(tmp_path)
    assert (counts["questions"], counts["items"], counts["matched"]) == (4, 8, 8)
    assert counts["leaks"] == {
        "question ids": 0,
        "judge reasons": 0,
        "claims": 0,
        "row and run names": 0,
        "prompt versions": 0,
    }
    page = (tmp_path / "out" / calibrate.HAND_PAGE_NAME).read_text(encoding="utf-8")
    data = calibrate.read_page_data(page)
    assert [i["id"] for i in data["items"]] == [f"h{n:02d}" for n in range(1, 9)]
    assert data["marksFormat"] == calibrate.HAND_MARKS_FORMAT
    assert calibrate.HAND_TITLE in page and calibrate.HAND_MARKS_FILE in page
    assert "SECRET" not in page  # no reason and no claim, anywhere
    key = json.loads((tmp_path / "out" / calibrate.HAND_KEY_NAME).read_text(encoding="utf-8"))
    for item, shown in zip(key["items"], data["items"], strict=True):
        assert shown["answer"].startswith(f"Answer of {item['row']} to {item['question_id']}")


@pytest.mark.parametrize(
    "planted",
    [
        "fb-q01",
        "SECRET-REASON-C-row10-fb-q02",
        "SECRET-REJUDGE-F-fb-q05",
        "SECRET-CLAIM-fb-q01",
        "row 10",
        "graph+citation",
        "naive",
        "f2",
    ],
)
def test_anything_planted_on_the_page_stops_the_hand_check(tmp_path, monkeypatch, planted):
    monkeypatch.setattr(calibrate, "GUIDE_PARAGRAPHS", [*calibrate.GUIDE_PARAGRAPHS, planted])
    with pytest.raises(ValueError, match="must not"):
        hand_prepare(tmp_path)
    assert not (tmp_path / "out").exists()  # nothing written


def test_the_page_data_must_be_exactly_the_shown_items():
    item = PageItem("h01", "q", "r", "a", ("p",) * 5)
    page = calibrate.build_page([item], "k")
    assert calibrate.hand_leak_counts(page, [item], {"x": ["zzz"]}) == {"x": 0}
    with pytest.raises(ValueError, match="exactly the shown texts"):
        calibrate.hand_leak_counts(page.replace('"answer": "a"', '"answer": "b"'), [item], {})
    extra = page.replace('"items":', '"row": "row10", "items":')
    with pytest.raises(ValueError, match="unexpected fields"):
        calibrate.hand_leak_counts(extra, [item], {})


def test_a_passage_or_answer_the_judge_did_not_see_stops_the_hand_check(tmp_path):
    def changed_fetch(chunk_ids, workspaces):
        texts = fake_fetch(chunk_ids, workspaces)
        first = sorted(texts)[0]
        texts[first] = (texts[first][0], "A passage the judge never saw.")
        return texts

    with pytest.raises(ValueError, match="passages are not the text the judge saw"):
        hand_prepare(tmp_path, fetch=changed_fetch)
    row1, rejudged, row10 = hand_files()
    cache = hand_cache(tmp_path, row1, rejudged, row10)
    for r in row10["results"]:
        if r["id"] == "fb-q02":
            r["answer_text"] = "An answer the judge never saw."
    with pytest.raises(ValueError, match="not found in the judge cache"):
        hand_prepare(tmp_path, files=(row1, rejudged, row10), cache=cache)
    assert not (tmp_path / "out").exists()


def hand_marks(key: dict, marks: dict[tuple[str, str], tuple[bool, bool]]) -> dict:
    """A marks file as the page downloads it, from marks by (question id, row)."""
    return {
        "format": calibrate.HAND_MARKS_FORMAT,
        "marks": [
            {
                "id": k["id"],
                "correct": marks[(k["question_id"], k["row"])][0],
                "supported": marks[(k["question_id"], k["row"])][1],
                "reason": "",
            }
            for k in key["items"]
        ],
    }


# Row 1: q01 yes/yes, q02 no/no, q03 yes/yes, q05 no/yes. Row 10: q01 yes/yes, q02 yes/yes,
# q03 no/no, q05 no/no.
WORKED_MARKS = {
    ("fb-q01", "row1"): (True, True),
    ("fb-q02", "row1"): (False, False),
    ("fb-q03", "row1"): (True, True),
    ("fb-q05", "row1"): (False, True),
    ("fb-q01", "row10"): (True, True),
    ("fb-q02", "row10"): (True, True),
    ("fb-q03", "row10"): (False, False),
    ("fb-q05", "row10"): (False, False),
}


def hand_labels(marks=WORKED_MARKS) -> dict:
    return {
        "labels": [
            {"question_id": q, "row": row, "correct": c, "supported": s, "reason": ""}
            for (q, row), (c, s) in marks.items()
        ]
    }


def test_corrected_scores_use_the_marks_on_the_labelled_answers_only():
    result = calibrate.hand_score(hand_labels(), *hand_files())
    # The judge: row 1 CS on q00, q01, q03, q05 (4); row 10 on q00, q02 (2).
    assert result["judge_cs"] == {"row1": 4, "row10": 2}
    # Corrected: row 1 q00 + q01 + q03 = 3; row 10 q00 + q01 + q02 = 3.
    assert result["corrected_cs"] == {"row1": 3, "row10": 3} and result["fall"] == 0
    assert result["change"]["mean"] == 0 and result["labelled"] == 8
    # Agreement with the judge's CS: row 1 on q01, q02, q03 (q05: the judge yes, the marks no);
    # row 10 on q02, q03 and q05 (q01: the judge no, the marks yes).
    assert result["marks_agree_with_judge"] == {"row1": 3, "row10": 3}
    every_no = {k: (False, False) for k in WORKED_MARKS}
    nothing = calibrate.hand_score(hand_labels(every_no), *hand_files())
    assert nothing["corrected_cs"] == {"row1": 1, "row10": 1}  # q00 alone, from the judge


def test_the_labels_must_be_exactly_the_answers_to_label():
    missing = dict(WORKED_MARKS)
    del missing[("fb-q05", "row10")]
    extra = {**WORKED_MARKS, ("fb-q00", "row1"): (True, True)}
    idk = {**WORKED_MARKS, ("fb-q04", "row10"): (True, True)}  # "I don't know": never labelled
    for marks in (missing, extra, idk):
        with pytest.raises(ValueError, match="exactly the answers"):
            calibrate.hand_score(hand_labels(marks), *hand_files())


@pytest.mark.parametrize(
    ("row1", "row10", "low", "fall", "interval"),
    [
        (81, 78, -0.04, True, True),  # a fall of 3 holds
        (81, 77, -0.04, False, True),  # a fall of 4 fails
        (63, 60, -0.04, True, True),  # relative: a fall of 3 holds far below 78
        (90, 86, -0.04, False, True),  # and a fall of 4 fails far above 78
        (81, 81, -0.0499, True, True),
        (81, 81, -0.050, True, False),  # must be above -0.050, unrounded
        (81, 81, -0.0500001, True, False),
    ],
)
def test_rule_1_on_the_corrected_numbers(row1, row10, low, fall, interval):
    assert calibrate.hand_rule_holds(row1, row10, low) == {"fall": fall, "interval": interval}


def test_rules_2_to_5_stand_as_measured(monkeypatch):
    # Eight questions give a wide interval; loosen its line so that rule 1 holds here.
    monkeypatch.setattr(calibrate, "HAND_MIN_INTERVAL_LOW", -1.0)
    kept = calibrate.hand_score(hand_labels(), *hand_files())
    assert kept["rule1"]["fall"] and kept["kept"]
    assert set(kept["rules_2_to_5"]) == set(HAND_CHECKS) - {"cs"}
    failing = calibrate.hand_score(
        hand_labels(), *hand_files({**HAND_CHECKS, "golden_correct": False})
    )
    assert failing["rule1"] == kept["rule1"] and not failing["kept"]
    # The measured rule 1 ("cs") is replaced by the corrected one, never read.
    replaced = calibrate.hand_score(hand_labels(), *hand_files({**HAND_CHECKS, "cs": False}))
    assert replaced["kept"]


def test_the_hand_check_from_page_to_decision(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(calibrate, "HAND_MIN_INTERVAL_LOW", -1.0)  # eight questions: see above
    row1, rejudged, row10 = hand_files()
    paths = {}
    for name, data in (("row1", row1), ("rejudged", rejudged), ("row10", row10)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(data), encoding="utf-8")
    out_dir = tmp_path / "hand"
    hand_prepare(tmp_path)  # the page step itself needs the database: built here with fakes
    (tmp_path / "out").rename(out_dir)
    key = json.loads((out_dir / calibrate.HAND_KEY_NAME).read_text(encoding="utf-8"))
    marks_file = tmp_path / "hand_check_marks.json"
    marks_file.write_text(json.dumps(hand_marks(key, WORKED_MARKS)), encoding="utf-8")
    labels = tmp_path / "row10_hand_labels.json"
    common = [
        "--row1-file",
        str(paths["row1"]),
        "--rejudged",
        str(paths["rejudged"]),
        "--row10-file",
        str(paths["row10"]),
        "--labels",
        str(labels),
        "--out-dir",
        str(out_dir),
    ]
    monkeypatch.setattr(calibrate, "LABELS_FILE", tmp_path / "no_calibration_labels.json")
    assert calibrate.main(["hand-check", "import-marks", str(marks_file), *common]) == 0
    written = json.loads(labels.read_text(encoding="utf-8"))
    assert written["version"] == "row10-hand-v0" and len(written["labels"]) == 8
    assert all(
        set(m) == {"question_id", "row", "correct", "supported", "reason"}
        for m in written["labels"]
    )
    assert calibrate.main(["hand-check", "import-marks", str(marks_file), *common]) == 1  # kept
    assert calibrate.main(["hand-check", "score", *common]) == 0
    out = capsys.readouterr().out
    assert "corrected CS: row 1 3 of 8, row 10 3 of 8" in out and "decision: KEPT" in out
    assert "Answer of" not in out and "Question" not in out and "SECRET" not in out
    report = json.loads((out_dir / calibrate.HAND_REPORT_NAME).read_text(encoding="utf-8"))
    assert report["corrected_cs"] == {"row1": 3, "row10": 3}


def test_hand_check_marks_and_calibration_marks_are_never_taken_for_each_other(tmp_path):
    hand_prepare(tmp_path)
    key = json.loads((tmp_path / "out" / calibrate.HAND_KEY_NAME).read_text(encoding="utf-8"))
    sample = [k["id"] for k in key["items"]]
    marks = hand_marks(key, WORKED_MARKS)
    calibrate.parse_marks(marks, sample, marks_format=calibrate.HAND_MARKS_FORMAT)
    with pytest.raises(ValueError, match="not a marks file"):
        calibrate.parse_marks(marks, sample)  # the calibration format
    marks["marks"].pop()
    with pytest.raises(ValueError, match="not fully marked"):
        calibrate.parse_marks(marks, sample, marks_format=calibrate.HAND_MARKS_FORMAT)


def test_earlier_calibration_marks_are_reported_for_information_only():
    earlier = {"labels": [{"id": "fb-q01", "correct": True, "supported": False}]}
    result = calibrate.hand_score(hand_labels(), *hand_files(), calibration_labels=earlier)
    assert result["earlier_calibration_marks"] == {
        "answers": 1,
        "correct_same": 1,
        "supported_same": 0,
    }
    assert result["kept"] == calibrate.hand_score(hand_labels(), *hand_files())["kept"]


# --- row 11, part 1: the free stage and the checking model's calibration -----------------------


class WordCounter:
    """A tokenizer for tests: one token per word."""

    def encode(self, text: str) -> list[str]:
        return text.split()


def calibration_files(n: int = 50) -> tuple[dict, dict, dict]:
    """A row 1 run of n judged answers, its v2/f2 verdicts, and labels for all of them."""
    ids = [f"fb-c{k:02d}" for k in range(n)]
    row1 = {"results": [_hand_result(q, "CS", "row1") for q in ids]}
    rejudged = {
        "verdicts": {
            q: {"correct": True, "supported": True, "correct_reason": "", "supported_reason": ""}
            for q in ids
        }
    }
    labels = {
        "labels": [
            {"id": q, "correct": True, "supported": k % 2 == 0, "reason": ""}
            for k, q in enumerate(ids)
        ]
    }
    return labels, row1, rejudged


class FakeChecker:
    """The checking model for tests: agrees with the label on the first ``agree`` questions."""

    def __init__(self, model, labels, *, agree=50, fail_at=None, bad_json_at=()):
        self.model = model
        self.supported = {m["id"]: m["supported"] for m in labels["labels"]}
        self.order = [m["id"] for m in labels["labels"]]
        self.agree, self.fail_at, self.bad_json_at = agree, fail_at, set(bad_json_at)
        self.calls = []

    def generate_json(self, system, user, schema, name):
        from src.generation.llm import LLMError, LLMResult

        qid = re.search(r"Question (fb-c\d+)\?", user).group(1)
        self.calls.append((qid, name))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise LLMError("model call failed: RateLimitError (status 429)")
        position = self.order.index(qid)
        verdict = self.supported[qid] if position < self.agree else not self.supported[qid]
        text = json.dumps({"answer_supported": verdict, "claims": []})
        if position in self.bad_json_at:
            text = '{"answer_supported": tr'
        return LLMResult(text=text, input_tokens=4000, output_tokens=30)


def run_calibration(tmp_path, *, model="gpt-5-nano", dry_run=False, yes=True, **fake):
    labels, row1, rejudged = calibration_files()
    made = []

    def make_llm(name):
        made.append(FakeChecker(name, labels, **fake))
        return made[-1]

    code = calibrate.check_calibration(
        labels,
        row1,
        rejudged,
        questions=fake_questions(row1),
        fetch_texts=fake_fetch,
        cache=hand_cache(tmp_path, row1, rejudged, {"results": []}),
        model=model,
        make_llm=make_llm,
        encoder=WordCounter(),
        out_dir=tmp_path / "row11",
        spend_file=tmp_path / "row11_spend.json",
        dry_run=dry_run,
        yes=yes,
    )
    return code, made


def test_the_calibration_dry_run_sends_nothing_and_writes_nothing(tmp_path, capsys):
    code, made = run_calibration(tmp_path, dry_run=True)
    out = capsys.readouterr().out
    assert code == 0 and made == []
    assert "50 calls" in out and "cap $0.05" in out and "nothing was sent" in out
    assert not (tmp_path / "row11").exists() and not (tmp_path / "row11_spend.json").exists()
    assert "Question fb-" not in out and "Answer of" not in out and "Passage text" not in out


def test_the_calibration_without_yes_only_shows_the_plan(tmp_path, capsys):
    code, made = run_calibration(tmp_path, yes=False)
    assert code == 2 and made == [] and "add --yes" in capsys.readouterr().out


@pytest.mark.parametrize(("agree", "passed"), [(50, True), (40, True), (39, False)])
def test_the_calibration_applies_the_pass_mark(tmp_path, capsys, agree, passed):
    code, (checker,) = run_calibration(tmp_path, agree=agree)
    out = capsys.readouterr().out
    assert code == 0 and len(checker.calls) == 50
    assert {name for _, name in checker.calls} == {"support_check"}
    result = json.loads((tmp_path / "row11" / "check_calibration_gpt-5-nano.json").read_text())
    assert (result["agree"], result["passed"]) == (agree, passed)
    assert f"agreement on supported: {agree} of 50" in out
    assert ("PASS" if passed else "FAIL") in out
    (entry,) = json.loads((tmp_path / "row11_spend.json").read_text())["entries"]
    assert entry["stage"] == "calibration" and entry["calls"] == 50
    assert entry["cost_usd"] == pytest.approx(50 * (4000 * 0.05 + 30 * 0.40) / 1e6)
    assert "Question fb-" not in out and "Answer of" not in out and "Passage text" not in out


def test_a_reply_that_does_not_fit_counts_as_a_disagreement(tmp_path):
    code, _ = run_calibration(tmp_path, bad_json_at={0, 1})
    result = json.loads((tmp_path / "row11" / "check_calibration_gpt-5-nano.json").read_text())
    assert code == 0 and result["agree"] == 48 and result["label_check"]["failed"] == 2


def test_the_calibration_is_never_run_twice(tmp_path):
    assert run_calibration(tmp_path)[0] == 0
    with pytest.raises(ValueError, match="never run twice"):
        run_calibration(tmp_path)


def test_the_scoring_judge_is_refused_as_the_checking_model(tmp_path):
    with pytest.raises(ValueError, match="scoring judge"):
        run_calibration(tmp_path, model="gpt-6-luna")
    assert not (tmp_path / "row11_spend.json").exists()


def test_a_substitute_has_its_own_cap_and_a_known_price(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError, match="no known price"):
        run_calibration(tmp_path, model="some-unpriced-model")
    monkeypatch.setitem(calibrate.ROW11_CAPS_USD, "substitute", 0.10)
    run_calibration(tmp_path, model="gpt-6.1-terra", dry_run=True)
    assert "row 11 substitute" in capsys.readouterr().out


def test_the_calibration_stops_before_a_call_that_could_pass_the_cap(tmp_path, monkeypatch, capsys):
    # A worst case here is about 250 words x $0.05/M + 600 x $0.40/M = $0.00025; each call bills
    # $0.000212. A cap of $0.0006 leaves room for exactly 2 calls.
    monkeypatch.setitem(calibrate.ROW11_CAPS_USD, "calibration", 0.0006)
    code, (checker,) = run_calibration(tmp_path)
    assert code == 2 and len(checker.calls) == 2
    assert "stopped" in capsys.readouterr().out
    assert not (tmp_path / "row11" / "check_calibration_gpt-5-nano.json").exists()
    (entry,) = json.loads((tmp_path / "row11_spend.json").read_text())["entries"]
    assert entry["calls"] == 2
    # A rerun counts what was spent: it stops before paying again.
    code, (again,) = run_calibration(tmp_path)
    assert code == 2 and again.calls == []


def test_an_api_error_stops_the_calibration_and_is_never_retried(tmp_path, capsys):
    code, (checker,) = run_calibration(tmp_path, fail_at=3)
    out = capsys.readouterr().out
    assert code == 2 and len(checker.calls) == 3  # the failed call was sent once
    assert "stopped: checking model error: model call failed: RateLimitError (status 429)" in out
    assert not (tmp_path / "row11" / "check_calibration_gpt-5-nano.json").exists()
    (entry,) = json.loads((tmp_path / "row11_spend.json").read_text())["entries"]
    assert entry["calls"] == 2  # the failed call billed nothing


def test_the_calibration_checks_the_passages_against_the_judge_cache(tmp_path):
    labels, row1, rejudged = calibration_files()

    def changed_fetch(chunk_ids, workspaces):
        texts = fake_fetch(chunk_ids, workspaces)
        first = sorted(texts)[0]
        texts[first] = (texts[first][0], "A passage the judge never saw.")
        return texts

    with pytest.raises(ValueError, match="not the text the judge saw"):
        calibrate.check_calibration(
            labels,
            row1,
            rejudged,
            questions=fake_questions(row1),
            fetch_texts=changed_fetch,
            cache=hand_cache(tmp_path, row1, rejudged, {"results": []}),
            model="gpt-5-nano",
            make_llm=lambda m: pytest.fail("nothing may be sent"),
            encoder=WordCounter(),
            out_dir=tmp_path / "row11",
            spend_file=tmp_path / "row11_spend.json",
            dry_run=True,
            yes=False,
        )


def free_stage_run(cs_flagged: int) -> dict:
    """Row 10 answers: 6 correct and supported, 2 unsupported, 1 "I don't know".

    A claim passes the checks with no model when its number is its cited passage's chunk id.
    """
    results = []
    cases = ["CS"] * 6 + ["CU", "WU", "IDK"]
    for k, case in enumerate(cases):
        qid = f"fb-q{k:02d}"
        r = _hand_result(qid, case, "row10")
        first_chunk = r["retrieved"][0]["chunk_id"]
        flagged = (case == "CS" and k < cs_flagged) or case == "WU"
        number = first_chunk + 1 if flagged else first_chunk
        r["citations"] = [] if case == "IDK" else [{"claim": f"It is {number}.", "source": 1}]
        results.append(r)
    return {"results": results}


@pytest.mark.parametrize(("cs_flagged", "stops"), [(3, False), (4, True)])
def test_the_free_stage_counts_flags_and_applies_stop_rule_1(tmp_path, cs_flagged, stops):
    row10 = free_stage_run(cs_flagged)
    result = calibrate.free_stage(
        row10,
        questions=fake_questions(row10),
        fetch_texts=fake_fetch,
        cache=hand_cache(tmp_path, {"results": []}, {"verdicts": {}}, row10),
        dry_run=False,
    )
    assert result["answers"] == 8  # "I don't know" is not checked
    assert result["totals"] == {
        "correct_supported": 6,
        "correct_unsupported": 1,
        "wrong_supported": 0,
        "wrong_unsupported": 1,
    }
    assert result["flagged"]["correct_supported"] == cs_flagged
    assert result["flagged"]["wrong_unsupported"] == 1
    assert result["flagged"]["correct_unsupported"] == 0
    assert result["stop_rule_1"]["stops"] is stops
    assert result["flagged_ids"]["wrong_unsupported"] == ["fb-q07"]


def test_the_free_stage_dry_run_reads_nothing(tmp_path):
    row10 = free_stage_run(0)
    result = calibrate.free_stage(
        row10,
        questions=fake_questions(row10),
        fetch_texts=lambda *a: pytest.fail("the database may not be read"),
        cache=JudgeCache(tmp_path / "empty.jsonl"),
        dry_run=True,
    )
    assert result == {"answers": 8, "claims": 8, "passages": 40}


def test_row11_refuses_unknown_steps():
    with pytest.raises(SystemExit):
        calibrate.main(["row11", "retry"])


# --- row 12, part one: the router's free checks ---------------------------------------------------


def row12_questions():
    """Six questions: 3 complex (two answerable), 3 simple (one unanswerable)."""
    from eval.datasets import EvalQuestion

    def q(qid, dataset, text, kind="single_fact", pages=(1,)):
        unanswerable = kind == "unanswerable"
        return EvalQuestion(
            id=qid,
            dataset=dataset,
            document=f"DOC-{qid}",
            question=text,
            expected_answer=None if unanswerable else "x",
            pages=[] if unanswerable else list(pages),
            type=kind,
        )

    return [
        q("g1", "golden", "How did revenue change?"),  # complex: a listed word
        q("g2", "golden", "What was revenue?"),
        q("f1", "financebench", "Revenue in FY2019 and FY2020?", "multi_section", (2, 3)),
        q("f2", "financebench", "What was the dividend?", "table_lookup"),
        q("f3", "financebench", "What is it? And why?", "unanswerable"),  # complex: two "?"
        q("f4", "financebench", "Who audits it?", "definition"),
    ]


def row12_row10(recall: dict[str, float]) -> dict:
    return {
        "results": [{"id": qid, "is_unanswerable": False, "recall": r} for qid, r in recall.items()]
        + [{"id": "f3", "is_unanswerable": True, "recall": None}]
    }


def row12_search(pages_at: dict[str, dict[int, list[int]]]):
    """A stand-in for the read-only search: chunk at rank n covers the given pages."""
    from src.common.types import RetrievedChunk

    asked = []

    def search_top(questions, k):
        asked.append((tuple(q.id for q in questions), k))
        found = {}
        for q in questions:
            ranks = pages_at.get(q.id, {})
            found[q.id] = [
                RetrievedChunk(document=q.document, pages=ranks.get(n, [99]), rank=n)
                for n in range(1, k + 1)
            ]
        return found

    return search_top, asked


def test_row12_free_checks_count_route_ceiling_and_control():
    search_top, asked = row12_search(
        {
            "g1": {7: [1]},  # found at rank 7: recall@5 0, @10 1
            "g2": {1: [1]},
            "f1": {2: [2], 12: [3]},  # half at rank 2, the rest at rank 12
            "f2": {3: [1]},
            "f4": {20: [1]},  # never found in the top 15
        }
    )
    row10 = row12_row10({"g1": 0.0, "g2": 1.0, "f1": 0.5, "f2": 1.0, "f4": 0.0})
    result = calibrate.row12_free_checks(row12_questions(), row10, search_top=search_top)

    router = result["router"]
    assert router["all"] == {"complex": 3, "simple": 3}
    assert router["by_set"] == {
        "golden": {"complex": 1, "simple": 1},
        "financebench": {"complex": 2, "simple": 2},
    }
    assert router["by_type"]["unanswerable"] == {"complex": 1, "simple": 0}
    assert router["by_type"]["multi_section"] == {"complex": 1, "simple": 0}
    assert router["by_rule"] == {"question_marks": 1, "years": 1, "words": 1, "length": 0}

    # Complex answerable: g1 (room 1.0) and f1 (room 0.5), over 5 answerable questions.
    assert result["ceiling"]["answerable_complex"] == 2
    assert result["ceiling"]["value"] == pytest.approx(1.5 / 5)
    assert result["ceiling"]["stops"] is False

    control = result["control"]
    assert asked == [(("g1", "g2", "f1", "f2", "f4"), 15)]  # answerable only, top 15
    assert control["recall@5_differs_from_row10"] == 0
    assert control["all"] == {
        "n": 5,
        "row10_recall@5": 0.5,
        "recall@10": 0.7,
        "recall@15": 0.8,
    }
    assert control["golden"]["recall@10"] == 1.0
    assert control["financebench"] == {
        "n": 3,
        "row10_recall@5": 0.5,
        "recall@10": 0.5,
        "recall@15": pytest.approx(0.6667, abs=1e-4),
    }
    assert "How did" not in json.dumps(result)  # no question text is kept


def test_row12_free_checks_stop_when_the_ceiling_is_below_0_030():
    search_top, _ = row12_search({q: {1: [1]} for q in ("g1", "g2", "f2", "f4")})
    # The complex answerable questions already have full recall: nothing to gain.
    row10 = row12_row10({"g1": 1.0, "g2": 1.0, "f1": 0.99, "f2": 1.0, "f4": 1.0})
    result = calibrate.row12_free_checks(row12_questions(), row10, search_top=search_top)
    assert result["ceiling"]["value"] == pytest.approx(0.002)
    assert result["ceiling"]["stops"] is True
    assert result["control"]["recall@5_differs_from_row10"] == 1  # f1: 0 found against 0.99


def test_row12_free_checks_need_exactly_row_10s_answerable_questions():
    search_top, _ = row12_search({})
    row10 = row12_row10({"g1": 0.0, "g2": 1.0, "f1": 0.5, "f2": 1.0})  # f4 is missing
    with pytest.raises(ValueError, match="exactly the answerable"):
        calibrate.row12_free_checks(row12_questions(), row10, search_top=search_top)


def test_row12_command_writes_counts_and_exits_2_when_the_ceiling_stops(
    tmp_path, monkeypatch, capsys
):
    import eval.datasets

    monkeypatch.setattr(eval.datasets, "load_datasets", lambda names: row12_questions())
    search_top, _ = row12_search({"g1": {1: [1]}, "f1": {1: [2, 3]}})
    monkeypatch.setattr(calibrate, "search_top_stored", search_top)
    for recall, code in (
        ({"g1": 1.0, "g2": 1.0, "f1": 1.0, "f2": 0.0, "f4": 0.0}, 2),
        ({"g1": 0.0, "g2": 1.0, "f1": 1.0, "f2": 0.0, "f4": 0.0}, 0),
    ):
        row10_file = tmp_path / "row10.json"
        row10_file.write_text(json.dumps(row12_row10(recall)), encoding="utf-8")
        argv = ["row12", "free-checks", "--row10-file", str(row10_file)]
        assert calibrate.main([*argv, "--out-dir", str(tmp_path / "row12")]) == code
        out = capsys.readouterr().out
        assert ("STOPS: row 12 ends" in out) is (code == 2)
        assert "Question" not in out and "revenue" not in out
    saved = json.loads((tmp_path / "row12" / "free_checks.json").read_text(encoding="utf-8"))
    assert saved["ceiling"]["stops"] is False
