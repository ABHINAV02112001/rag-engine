"""Judge calibration: hand labels against the judge's verdicts on 50 of row 1's judged answers.

The rules (the draw of the 50, the pass marks) are written in eval/notes/answers.md, "Judge
calibration", before any label was made. This file carries them out in three commands:

  prepare        draw the 50 answers; write the labelling page, the list of drawn question ids and
                 the judge's verdicts, as three separate local files in eval/results/calibration/
                 (ignored by git)
  import-marks   check the marks downloaded from the page and write eval/judge_labels_v0.json
  report         compare the labels with the judge's verdicts and apply the pass marks
  demo           write a demo page from made-up answers, to try the page before the real one
  hand-check     row 10's hand check, in three steps (rule in eval/notes/answers.md). The check
                 was never carried out: no answer was labelled, so there are no marks to import
                   prepare       write the page and its key file (reads only; no model call)
                   import-marks  check the downloaded marks; write eval/row10_hand_labels.json
                   score         corrected CS for both rows, the paired change and rule 1
  row11          row 11, part 1 (rules in eval/notes/answers.md, "Row 11: settings fixed ..."):
                   free-stage    the checks with no model on row 10's answers ($0, reads only)
                   calibrate     the checking model on the 50 labels; --dry-run, then --yes
  row12          row 12, part one (rules in eval/notes/answers.md, "Row 12: settings fixed ..."):
                   free-checks   router counts, the ceiling and the top-10/15 control ($0)
  fix            the registered judge fix (prompts v2 and f2), in four stages:
                   dry-run    count calls, tokens and dollars; sends nothing
                   design     judge the 30 design answers (decides nothing)
                   held-out   judge the 20 held-out answers, exactly once (decides)
                   rejudge    judge all of row 1's judged answers again; only after a passed
                              held-out test, or with --accept-failed-calibration once the decision
                              to continue is committed in eval/notes/answers.md
                 Every paid stage needs --yes, checks the $2.00 cap before it starts and before
                 every call, and records what it spent.

import-marks and report take --demo to work on the demo files instead. Demo marks have their own
format and "demo-" ids, and the demo can never write eval/judge_labels_v0.json.

Safety and privacy:
  * The page shows the question, the reference answer, the model's answer and the 5 passages. It
    never holds the judge's verdicts, reasons or group names: it is built from ``PageItem``, which
    has no field for them, and a test checks the written file.
  * Passage text is read from the database in a read-only transaction, filtered by workspace.
    Nothing is written there and nothing is sent to OpenAI. The passages are checked against the
    judge's saved cache keys, so the page shows exactly the text the judge saw.
  * The labels file holds question ids, two marks and a one-word reason only.
  * Nothing here prints a question, an answer or document text: only counts and question ids.
  * Retrieved text is untrusted. The page puts every text on screen as plain text, never as HTML,
    and the embedded data cannot close its own script block.
"""

import argparse
import hashlib
import html
import json
import math
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.experiments.verify import (
    CALIBRATION_PASS_MARK,
    CALIBRATION_SIZE,
    CHECK_EFFORT,
    CHECK_MODEL,
    CHECK_PROMPT_VERSION,
    CHECK_SCHEMA,
    CHECK_SCHEMA_NAME,
    MAX_MEAN_LATENCY_S,
    STOP_RULE_1_MAX_CS_FLAGS,
    CheckResult,
    Claim,
    build_check_prompt,
    calibration_result,
    flag_counts,
    free_checks,
    parse_check_reply,
    projected_latency,
    require_checking_model,
    stop_rule_1,
    stop_rule_2,
)
from eval.judge import (
    JudgeCache,
    JudgeError,
    JudgeUsage,
    RevisedJudge,
    build_faithfulness_prompt_f2,
    build_prompt_v2,
    cache_key,
    cache_key_v2,
    estimate_cost,
    estimate_tokens,
    faithfulness_cache_key,
    faithfulness_cache_key_f2,
    make_openai_invoke,
)
from eval.metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, paired_bootstrap, percentile
from src.generation.llm import MAX_ANSWER_TOKENS

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"  # ignored by git
CALIBRATION_DIR = RESULTS_DIR / "calibration"
ROW1_RUN_FILE = RESULTS_DIR / "20261129T045027Z_golden+financebench_naive.json"
JUDGE_CACHE_FILE = RESULTS_DIR / "judge_cache.jsonl"
LABELS_FILE = EVAL_DIR / "judge_labels_v0.json"  # the committed output
PAGE_NAME = "labelling_page.html"
SAMPLE_NAME = "sample.json"
VERDICTS_NAME = "judge_verdicts.json"
REPORT_NAME = "report.json"
DEMO_PAGE_NAME = "demo_page.html"
DEMO_SAMPLE_NAME = "demo_sample.json"
DEMO_VERDICTS_NAME = "demo_verdicts.json"
DEMO_LABELS_NAME = "demo_labels.json"
DEMO_REPORT_NAME = "demo_report.json"
DATASETS = ["golden", "financebench"]
WORKSPACES = {"golden": "eval-golden", "financebench": "eval-financebench"}  # as in eval/run.py

# Pre-registered in eval/notes/answers.md. A change to any of these is a new calibration.
SEED = BOOTSTRAP_SEED  # 20261201: the draw, the page order and the bootstrap
GROUP_QUOTAS: dict[str, int] = {
    "correct_supported": 14,
    "correct_unsupported": 14,
    "wrong_supported": 11,
    "wrong_unsupported": 11,
}
SAMPLE_SIZE = sum(GROUP_QUOTAS.values())
PASS_CORRECT = 43  # of 50 (0.85)
PASS_SUPPORTED = 40  # of 50 (0.80)

LABELS_VERSION = "v0"
MARKS_FORMAT = "judge-calibration-marks-v0"
DEMO_MARKS_FORMAT = "judge-calibration-marks-demo"
DEMO_PREFIX = "demo-"
# A reason is one word: lower-case letters, digits and hyphens, at most 24 characters, or empty.
REASON_PATTERN = re.compile(r"(?:[a-z0-9][a-z0-9-]{0,23})?")

# The labelling guide at the top of the page. It uses the judge's own definitions (correctness
# prompt v1, faithfulness prompt f1) so that the labels and the verdicts answer the same question.
# The examples are made up, one per question type, and are not taken from any evaluation question.
GUIDE_PARAGRAPHS = [
    "Mark each answer twice. The two marks are separate: an answer can be correct but not "
    "supported, or supported but wrong.",
    "Correct? Compare the answer with the reference answer only. Mark yes if it states the same "
    "facts. Compare facts, not wording: different phrasing, order or formatting is fine. Numbers "
    "must agree; rounding or a change of units is fine only when the value is the same. Extra "
    "correct detail is fine. Mark no if the answer contradicts the reference, leaves out a "
    "required part of it, or says it cannot answer.",
    "Supported? Compare the answer with the 5 passages only. Mark yes if every factual claim in "
    "it (every number, name, date and conclusion) is stated in the passages or follows directly "
    "from them. Do not use outside knowledge, even when the answer is true in the real world. "
    "Mark no if any claim is missing from the passages, goes beyond them or contradicts them. "
    "Rounding or a change of units is fine only when the value is the same.",
    "Reason: optional, one word, such as number, missing, extra, units, memory or partial.",
]
GUIDE_EXAMPLES = [
    "Single fact. Reference: $1,577 million. Answer: $1.577 billion. Correct: yes, the same "
    "value in other units.",
    "Several sections. Reference: revenue rose and the margin fell. Answer: revenue rose. "
    "Correct: no, it leaves out a required part.",
    "Table lookup. The answer gives the right figure, but no passage shows that figure. "
    "Supported: no, even though the answer is correct.",
]


PAGE_TITLE = "Labelling: judge calibration"
MARKS_FILE_NAME = "judge_marks_v0.json"  # the name the page gives the downloaded marks
DEMO_TITLE = "DEMO - Labelling: judge calibration"
DEMO_BANNER = (
    '<p class="demo">DEMO: 5 made-up answers about an invented company, for trying the page. '
    "Nothing here comes from the evaluation, and these marks are not used.</p>\n"
)


def group_of(correct: bool, supported: bool) -> str:
    return f"{'correct' if correct else 'wrong'}_{'supported' if supported else 'unsupported'}"


# --- reading row 1 and drawing the 50 ----------------------------------------------------------


@dataclass(frozen=True)
class JudgedAnswer:
    """One judged answer of the run, with the judge's two verdicts. Never put on the page."""

    id: str
    dataset: str
    answer: str
    chunk_ids: tuple[int, ...]  # the passages shown to the model, in rank order
    judge_correct: bool
    judge_supported: bool

    @property
    def group(self) -> str:
        return group_of(self.judge_correct, self.judge_supported)


def judged_answers(run: Mapping[str, Any]) -> list[JudgedAnswer]:
    """The answers the judge saw: every answer except "I don't know" (and empty answers)."""
    answers = []
    for r in run["results"]:
        if not r.get("judged"):
            continue
        if r.get("correct") is None or r.get("faithful") is None:
            raise ValueError(f"question {r['id']}: a judged answer has no verdict")
        ordered = sorted(r["retrieved"], key=lambda c: c["rank"])
        answers.append(
            JudgedAnswer(
                id=r["id"],
                dataset=r["dataset"],
                answer=r["answer_text"],
                chunk_ids=tuple(c["chunk_id"] for c in ordered),
                judge_correct=bool(r["correct"]),
                judge_supported=bool(r["faithful"]),
            )
        )
    return answers


def draw_sample(answers: Sequence[JudgedAnswer], seed: int = SEED) -> list[str]:
    """The drawn question ids, in the shuffled order the labelling page shows them.

    One generator on the seed draws each group's quota from its sorted ids, in the order of
    GROUP_QUOTAS. The 50 are then sorted and shuffled by a fresh generator on the same seed, so the
    page does not show the groups in sequence. The same seed always gives the same list.
    """
    ids = [a.id for a in answers]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids among the judged answers")
    by_group: dict[str, list[str]] = {group: [] for group in GROUP_QUOTAS}
    for a in answers:
        by_group[a.group].append(a.id)
    rng = random.Random(seed)
    drawn: list[str] = []
    for group, quota in GROUP_QUOTAS.items():
        members = sorted(by_group[group])
        if len(members) < quota:
            raise ValueError(f"group {group} has {len(members)} answers, fewer than {quota}")
        drawn.extend(rng.sample(members, quota))
    order = sorted(drawn)
    random.Random(seed).shuffle(order)
    return order


# --- the labelling page ------------------------------------------------------------------------


@dataclass(frozen=True)
class PageItem:
    """What the labelling page shows for one answer. It has no field for any verdict."""

    id: str
    question: str
    reference: str
    answer: str
    passages: tuple[str, ...]


_FILLER = (
    "(Demo) Harbourline Ferries is an invented ferry operator used only in this demo page.",
    "(Demo) The company's head office is in the invented town of Saltmere.",
    "(Demo) Crossings were delayed by fog on 14 days during the year.",
    "(Demo) The board met eight times during the year.",
)


def _demo_item(n: int, question: str, reference: str, answer: str, key_passage: str) -> PageItem:
    return PageItem(
        id=f"{DEMO_PREFIX}{n}",
        question=f"(Demo) {question}",
        reference=reference,
        answer=answer,
        passages=(f"(Demo) {key_passage}", *_FILLER),
    )


# Made-up answers with made-up verdicts (correct, supported): every group appears at least once.
# All invented: the company, the numbers and the passages come from no document.
DEMO_ITEMS: list[tuple[PageItem, bool, bool]] = [
    (
        _demo_item(
            1,
            "What was Harbourline Ferries' total revenue in fiscal 2031?",
            "$412 million.",
            "Revenue was $0.412 billion in fiscal 2031.",
            "Total revenue for fiscal 2031 was $412 million, up from $389 million.",
        ),
        True,
        True,
    ),
    (
        _demo_item(
            2,
            "How many vessels did Harbourline operate at the end of 2031?",
            "38 vessels.",
            "It operated 38 vessels and carried 2.1 million passengers.",
            "At year end the fleet counted 38 vessels.",
        ),
        True,
        False,
    ),
    (
        _demo_item(
            3,
            "What were Harbourline's operating margin and net debt at the end of 2031?",
            "An operating margin of 11.2% and net debt of $96 million.",
            "The operating margin was 11.2%.",
            "The operating margin for 2031 was 11.2%.",
        ),
        False,
        True,
    ),
    (
        _demo_item(
            4,
            "Which port did Harbourline add to its routes in 2031?",
            "Port Ellery.",
            "Harbourline added Cape Morrow in 2031.",
            "In 2031 the company added Port Ellery to its routes.",
        ),
        False,
        False,
    ),
    (
        _demo_item(
            5,
            "What dividend per share did Harbourline declare for 2031?",
            "$0.48 per share.",
            "A dividend of $0.48 per share.",
            "The board approved a new ticketing system for 2032.",
        ),
        True,
        False,
    ),
]


# Chunk id -> (workspace, text), read without writing. Takes the ids and each id's workspace.
FetchTexts = Callable[[Sequence[int], Mapping[int, str]], Mapping[int, tuple[str, str]]]


def fetch_chunk_texts(
    chunk_ids: Sequence[int], workspaces: Mapping[int, str]
) -> dict[int, tuple[str, str]]:
    """Read the passages' text from the database in a read-only transaction."""
    from src.common.db import connect  # here, so that tests never need a database

    with connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, workspace_id, text FROM chunks "
                "WHERE id = ANY(%s) AND workspace_id = ANY(%s)",
                (list(chunk_ids), sorted(set(workspaces.values()))),
            )
            rows = {row[0]: (row[1], row[2]) for row in cur.fetchall()}
        conn.rollback()
    return rows


def _safe_json(data: Any) -> str:
    """JSON that cannot close its <script> block or open a comment, whatever the text holds."""
    text = json.dumps(data, ensure_ascii=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def build_page(
    items: Sequence[PageItem],
    sample_key: str,
    *,
    demo: bool = False,
    title: str = PAGE_TITLE,
    marks_format: str = MARKS_FORMAT,
    marks_file: str = MARKS_FILE_NAME,
) -> str:
    """One self-contained HTML page that works offline. Marks are kept in the browser.

    The demo page uses the same template and code, with a DEMO banner, its own marks format and
    its own place in the browser's storage, so demo marks never mix with real ones. The hand check
    of row 10 uses it too, with its own title, marks format and downloaded file name.
    """
    data = {
        "key": (DEMO_PREFIX + sample_key) if demo else sample_key,
        "marksFormat": DEMO_MARKS_FORMAT if demo else marks_format,
        "items": [
            {
                "id": item.id,
                "question": item.question,
                "reference": item.reference,
                "answer": item.answer,
                "passages": list(item.passages),
            }
            for item in items
        ],
    }
    guide = "\n".join(f"<p>{html.escape(p, quote=False)}</p>" for p in GUIDE_PARAGRAPHS)
    examples = "\n".join(f"<li>{html.escape(e, quote=False)}</li>" for e in GUIDE_EXAMPLES)
    return (
        PAGE_TEMPLATE.replace("{{TITLE}}", DEMO_TITLE if demo else title)
        .replace("{{BANNER}}", DEMO_BANNER if demo else "")
        .replace("{{GUIDE}}", guide)
        .replace("{{EXAMPLES}}", examples)
        .replace(f'link.download = "{MARKS_FILE_NAME}";', f'link.download = "{marks_file}";')
        .replace("{{DATA}}", _safe_json(data))
    )


def read_page_data(page: str) -> dict[str, Any]:
    """The data embedded in a labelling page (used by tests and checks)."""
    match = re.search(
        r'<script id="page-data" type="application/json">(.*?)</script>', page, re.DOTALL
    )
    if match is None:
        raise ValueError("no page data found")
    return json.loads(match.group(1))


def page_items(
    sample: Sequence[str],
    answers: Mapping[str, JudgedAnswer],
    questions: Mapping[str, tuple[str, str]],
    texts: Mapping[int, tuple[str, str]],
) -> list[PageItem]:
    items = []
    for qid in sample:
        a = answers[qid]
        expected = WORKSPACES[a.dataset]
        passages = []
        for chunk_id in a.chunk_ids:
            found = texts.get(chunk_id)
            if found is None or not found[1]:
                raise ValueError(f"question {qid}: passage {chunk_id} was not found")
            if found[0] != expected:
                raise ValueError(f"question {qid}: passage {chunk_id} is not in {expected}")
            passages.append(found[1])
        question, reference = questions[qid]
        items.append(PageItem(qid, question, reference, a.answer, tuple(passages)))
    return items


def check_against_judge_cache(
    items: Sequence[PageItem],
    answers: Mapping[str, JudgedAnswer],
    cache: JudgeCache,
    model: str,
    reasoning_effort: str | None,
    *,
    revised: bool = False,
) -> None:
    """Stop unless each item rebuilds the judge's own cache keys, with the run's verdicts.

    The keys hash the exact question, reference, answer and passages the judge was given, so a
    match proves the page shows the same text the judge saw. ``revised`` uses the keys of the
    revised judge (prompts v2 and f2) instead of v1 and f1.
    """
    for item in items:
        a = answers[item.id]
        if revised:
            grade_key = cache_key_v2(
                model, reasoning_effort, item.question, item.reference, a.answer
            )
            check_key = faithfulness_cache_key_f2(
                model, reasoning_effort, item.question, item.passages, a.answer
            )
        else:
            grade_key = cache_key(model, reasoning_effort, item.question, item.reference, a.answer)
            check_key = faithfulness_cache_key(model, reasoning_effort, item.passages, a.answer)
        graded = cache.get(grade_key)
        if graded is None:
            raise ValueError(f"question {item.id}: question or answer not found in the judge cache")
        checked = cache.get(check_key)
        if checked is None:
            raise ValueError(f"question {item.id}: the passages are not the text the judge saw")
        if graded.correct != a.judge_correct or checked.correct != a.judge_supported:
            raise ValueError(f"question {item.id}: the run's verdicts differ from the judge cache")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(
    run: Mapping[str, Any],
    *,
    run_file_name: str,
    questions: Mapping[str, tuple[str, str]],
    fetch_texts: FetchTexts,
    cache: JudgeCache,
    out_dir: Path,
) -> dict[str, int]:
    """Draw the 50, check every text against the judge cache, then write the three local files.

    Nothing is written unless every check passes.
    """
    answers = judged_answers(run)
    by_id = {a.id: a for a in answers}
    sample = draw_sample(answers)
    workspaces = {c: WORKSPACES[by_id[q].dataset] for q in sample for c in by_id[q].chunk_ids}
    texts = fetch_texts(sorted(workspaces), workspaces)
    items = page_items(sample, by_id, questions, texts)
    judge = run["run"]["judge"]
    check_against_judge_cache(items, by_id, cache, judge["model"], judge.get("reasoning_effort"))

    sample_key = hashlib.sha256("\n".join(sample).encode("utf-8")).hexdigest()[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / SAMPLE_NAME,
        {"seed": SEED, "run_file": run_file_name, "sample_key": sample_key, "question_ids": sample},
    )
    _write_json(
        out_dir / VERDICTS_NAME,
        {
            "seed": SEED,
            "run_file": run_file_name,
            "judge": {"model": judge["model"], "reasoning_effort": judge.get("reasoning_effort")},
            "items": [
                {
                    "id": q,
                    "group": by_id[q].group,
                    "judge_correct": by_id[q].judge_correct,
                    "judge_supported": by_id[q].judge_supported,
                }
                for q in sample
            ],
        },
    )
    (out_dir / PAGE_NAME).write_text(build_page(items, sample_key), encoding="utf-8")
    return {"judged": len(answers), "drawn": len(sample), "passages": len(workspaces)}


# --- the demo page ------------------------------------------------------------------------------


def write_demo(out_dir: Path) -> None:
    """Write the demo page, its sample list and its made-up verdicts. Reads nothing real."""
    sample = [item.id for item, _, _ in DEMO_ITEMS]
    sample_key = hashlib.sha256("\n".join(sample).encode("utf-8")).hexdigest()[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / DEMO_SAMPLE_NAME,
        {"demo": True, "sample_key": sample_key, "question_ids": sample},
    )
    _write_json(
        out_dir / DEMO_VERDICTS_NAME,
        {
            "demo": True,
            "items": [
                {
                    "id": item.id,
                    "group": group_of(correct, supported),
                    "judge_correct": correct,
                    "judge_supported": supported,
                }
                for item, correct, supported in DEMO_ITEMS
            ],
        },
    )
    page = build_page([item for item, _, _ in DEMO_ITEMS], sample_key, demo=True)
    (out_dir / DEMO_PAGE_NAME).write_text(page, encoding="utf-8")


# --- the marks and the labels file -------------------------------------------------------------


def parse_marks(
    raw: Any, sample: Sequence[str], *, demo: bool = False, marks_format: str = MARKS_FORMAT
) -> list[dict[str, Any]]:
    """Check a marks file downloaded from the page. Returns the marks in page order.

    Real marks and demo marks have different formats and ids, so neither is taken for the other;
    the hand check's marks have a format of their own too.
    """
    if not all(qid.startswith(DEMO_PREFIX) == demo for qid in sample):
        raise ValueError("the sample file does not match --demo")
    expected = DEMO_MARKS_FORMAT if demo else marks_format
    if not isinstance(raw, dict) or raw.get("format") != expected:
        page = "demo page" if demo else "labelling page"
        raise ValueError(f"this is not a marks file downloaded from the {page}")
    marks = raw.get("marks")
    if not isinstance(marks, list):
        raise ValueError("the marks file has no list of marks")
    wanted = set(sample)
    seen: dict[str, dict[str, Any]] = {}
    for mark in marks:
        if not isinstance(mark, dict) or set(mark) != {"id", "correct", "supported", "reason"}:
            raise ValueError("a mark has missing or unexpected fields")
        qid = mark["id"]
        if qid not in wanted:
            raise ValueError(f"a mark is for question {qid!r}, which is not in the sample")
        if qid in seen:
            raise ValueError(f"question {qid} is marked twice")
        for field in ("correct", "supported"):
            if not isinstance(mark[field], bool):
                raise ValueError(f"question {qid}: '{field}' is not marked yes or no")
        reason = mark["reason"]
        if not isinstance(reason, str) or not REASON_PATTERN.fullmatch(reason):
            raise ValueError(
                f"question {qid}: the reason must be one word "
                "(lower-case letters, digits or hyphens, at most 24 characters)"
            )
        seen[qid] = mark
    missing = [qid for qid in sample if qid not in seen]
    if missing:
        raise ValueError(f"{len(missing)} of {len(sample)} answers are not fully marked")
    return [
        {
            "id": qid,
            "correct": seen[qid]["correct"],
            "supported": seen[qid]["supported"],
            "reason": seen[qid]["reason"],
        }
        for qid in sample
    ]


def labels_document(marks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The committed labels: question ids, two marks and a one-word reason. No text."""
    return {
        "version": LABELS_VERSION,
        "seed": SEED,
        "labels": [
            {
                "id": m["id"],
                "correct": m["correct"],
                "supported": m["supported"],
                "reason": m["reason"],
            }
            for m in marks
        ],
    }


# --- the agreement report ----------------------------------------------------------------------


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Agreement beyond chance between two yes/no raters. None when chance agreement is 1."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equally long, non-empty lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    a_yes, b_yes = sum(a) / n, sum(b) / n
    chance = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def bootstrap_interval(
    values: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED
) -> list[float]:
    """A 95% interval for the mean, by the same resampling as eval.metrics.paired_bootstrap."""
    n = len(values)
    rng = random.Random(seed)
    means = [sum(rng.choices(values, k=n)) / n for _ in range(resamples)]
    return [percentile(means, 2.5), percentile(means, 97.5)]


def measure_agreement(
    human: Mapping[str, bool],
    judge: Mapping[str, bool],
    groups: Mapping[str, str],
    *,
    pass_mark: int | None,
) -> dict[str, Any]:
    if set(human) != set(judge) or set(human) != set(groups):
        raise ValueError("the labels and the verdicts must cover the same questions")
    ids = sorted(human)
    agree = [human[i] == judge[i] for i in ids]
    by_group = {
        group: {
            "agree": sum(ok for i, ok in zip(ids, agree, strict=True) if groups[i] == group),
            "n": sum(1 for i in ids if groups[i] == group),
        }
        for group in GROUP_QUOTAS
    }
    k = sum(agree)
    return {
        "agree": k,
        "n": len(ids),
        "rate": k / len(ids),
        "kappa": cohen_kappa([human[i] for i in ids], [judge[i] for i in ids]),
        "interval": bootstrap_interval([float(x) for x in agree]),
        "by_group": by_group,
        "human_yes_judge_no": sum(1 for i in ids if human[i] and not judge[i]),
        "human_no_judge_yes": sum(1 for i in ids if not human[i] and judge[i]),
        "pass_mark": pass_mark,
        "passed": None if pass_mark is None else k >= pass_mark,
    }


def report(
    labels: Mapping[str, Any], verdicts: Mapping[str, Any], *, demo: bool = False
) -> dict[str, Any]:
    """Agreement on both measures. The demo has 5 answers, so no pass mark is applied to it."""
    human = {x["id"]: x for x in labels["labels"]}
    judge = {x["id"]: x for x in verdicts["items"]}
    size = len(DEMO_ITEMS) if demo else SAMPLE_SIZE
    if len(human) != size or set(human) != set(judge):
        raise ValueError(f"the labels and the verdicts must cover the same {size} questions")
    if not all(i.startswith(DEMO_PREFIX) == demo for i in human):
        raise ValueError("the labels do not match --demo")
    groups = {i: judge[i]["group"] for i in judge}
    correctness = measure_agreement(
        {i: human[i]["correct"] for i in human},
        {i: judge[i]["judge_correct"] for i in judge},
        groups,
        pass_mark=None if demo else PASS_CORRECT,
    )
    faithfulness = measure_agreement(
        {i: human[i]["supported"] for i in human},
        {i: judge[i]["judge_supported"] for i in judge},
        groups,
        pass_mark=None if demo else PASS_SUPPORTED,
    )
    return {
        "demo": demo,
        "seed": SEED,
        "resamples": BOOTSTRAP_RESAMPLES,
        "correctness": correctness,
        "faithfulness": faithfulness,
        "passed": None if demo else correctness["passed"] and faithfulness["passed"],
    }


def _print_measure(name: str, m: Mapping[str, Any]) -> None:
    kappa = "undefined" if m["kappa"] is None else f"{m['kappa']:.3f}"
    low, high = m["interval"]
    if m["pass_mark"] is None:
        verdict = "no pass mark (demo)"
    else:
        verdict = f"pass mark {m['pass_mark']}: " + ("PASS" if m["passed"] else "FAIL")
    print(
        f"{name}: agree on {m['agree']} of {m['n']} ({m['rate']:.3f}), {verdict}. "
        f"kappa {kappa}; 95% interval {low:.3f} to {high:.3f}"
    )
    for group, g in m["by_group"].items():
        print(f"  {group}: {g['agree']} of {g['n']}")


# --- the judge fix (registered in eval/notes/answers.md, "Judge fix: settings fixed before any
# call")

FIX_MODEL = "gpt-6-luna"  # unchanged: the fix is a prompt revision, not a model change
FIX_EFFORT = "none"
FIX_CAP_USD = 2.00  # for the whole judge fix: design, held-out and re-judging row 1
FIX_PASS_MARK = 17  # of the 20 held-out answers, on both measures
HELD_OUT_PER_GROUP = 5
# The split as written in eval/notes/answers.md. The tool recomputes it and stops if it differs.
HELD_OUT_IDS = (
    "fb-00215", "fb-00299", "fb-00460", "fb-00651", "fb-00723",
    "fb-00790", "fb-00859", "fb-00956", "fb-00995", "fb-01009",
    "fb-01319", "fb-01482", "fb-01488", "fb-01490", "fb-01902",
    "fb-10420", "nist-13", "paper-03", "paper-08", "paper-11",
)  # fmt: skip
FIX_STAGES = ("design", "held-out", "rejudge")
FIX_SPEND_NAME = "fix_spend.json"
FIX_DESIGN_NAME = "fix_design.json"
FIX_HELD_OUT_NAME = "fix_held_out.json"
FIX_LOCK_NAME = "fix_held_out.lock.json"
ROW1_REJUDGED_NAME = "row1_rejudged_v2_f2.json"
FIX_OVERRIDE_NAME = "fix_rejudge_override.json"
# The section of eval/notes/answers.md that records the decision to continue after the failed
# calibration. --accept-failed-calibration needs it in the committed file (HEAD).
DECISION_NOTES = "eval/notes/answers.md"
DECISION_HEADING = "### Decision after the failed judge calibration"
ABSTAIN_REPLY = "I don't know."  # as in src/generation/answer.py; a test checks they match

# Builds the real model call for a given usage counter (replaced by a fake in tests).
InvokeFactory = Callable[[JudgeUsage], Callable[[str, str], Any]]


class HeldOutAlreadyRun(ValueError):
    """The held-out test has been started before. It is never run a second time."""


def split_labelled(groups: Mapping[str, str], seed: int = SEED) -> tuple[list[str], list[str]]:
    """(design, held_out): one generator on the seed takes 5 held-out ids from each group.

    The groups are taken in the order of GROUP_QUOTAS, each from its sorted ids.
    """
    rng = random.Random(seed)
    held: list[str] = []
    for group in GROUP_QUOTAS:
        members = sorted(i for i in groups if groups[i] == group)
        if len(members) < HELD_OUT_PER_GROUP:
            raise ValueError(f"group {group} has fewer than {HELD_OUT_PER_GROUP} labelled answers")
        held.extend(rng.sample(members, HELD_OUT_PER_GROUP))
    held_set = set(held)
    return sorted(i for i in groups if i not in held_set), sorted(held)


@dataclass
class FixContext:
    """Everything the fix stages read. Built from local files and a read-only database read."""

    run: Mapping[str, Any]
    labels: Mapping[str, Mapping[str, Any]]  # question id -> the labeller's marks
    old: Mapping[str, Mapping[str, Any]]  # question id -> row 1's verdicts and group
    questions: Mapping[str, tuple[str, str]]
    fetch_texts: FetchTexts
    cache: JudgeCache
    out_dir: Path
    expected_held_out: Sequence[str] | None = HELD_OUT_IDS

    def split(self) -> tuple[list[str], list[str]]:
        if set(self.labels) != set(self.old) or len(self.labels) != SAMPLE_SIZE:
            raise ValueError(
                f"the labels and the verdicts must cover the same {SAMPLE_SIZE} answers"
            )
        design, held = split_labelled({i: v["group"] for i, v in self.old.items()})
        if self.expected_held_out is not None and held != sorted(self.expected_held_out):
            raise ValueError(
                "the held-out split differs from the one registered in eval/notes/answers.md"
            )
        return design, held

    def all_judged(self) -> list[str]:
        return [a.id for a in judged_answers(self.run)]


def _is_abstention(answer: str) -> bool:
    return not answer.strip() or answer.strip() == ABSTAIN_REPLY


def items_for(ctx: FixContext, ids: Sequence[str]) -> list[PageItem]:
    """The texts of these answers, checked against row 1's own cache keys (the text it judged)."""
    answers = {a.id: a for a in judged_answers(ctx.run)}
    missing = [i for i in ids if i not in answers]
    if missing:
        raise ValueError(f"{len(missing)} answers were not judged in row 1 and cannot be judged")
    workspaces = {c: WORKSPACES[answers[i].dataset] for i in ids for c in answers[i].chunk_ids}
    texts = ctx.fetch_texts(sorted(workspaces), workspaces)
    items = page_items(ids, answers, ctx.questions, texts)
    judge = ctx.run["run"]["judge"]
    check_against_judge_cache(
        items, answers, ctx.cache, judge["model"], judge.get("reasoning_effort")
    )
    return items


def _fix_calls(item: PageItem) -> list[tuple[str, str, str]]:
    """(cache key, system, user) of the two v2/f2 calls for one answer."""
    c_system, c_user = build_prompt_v2(item.question, item.reference, item.answer)
    f_system, f_user = build_faithfulness_prompt_f2(item.question, item.passages, item.answer)
    return [
        (
            cache_key_v2(FIX_MODEL, FIX_EFFORT, item.question, item.reference, item.answer),
            c_system,
            c_user,
        ),
        (
            faithfulness_cache_key_f2(
                FIX_MODEL, FIX_EFFORT, item.question, item.passages, item.answer
            ),
            f_system,
            f_user,
        ),
    ]


def fix_dry_run(ctx: FixContext) -> list[dict[str, Any]]:
    """What each stage would send, in order. A call already saved, or counted for an earlier
    stage, is free. Nothing is sent anywhere."""
    design, held = ctx.split()
    stages = {"design": design, "held-out": held, "rejudge": ctx.all_judged()}
    items = {item.id: item for item in items_for(ctx, stages["rejudge"])}
    seen: set[str] = set()
    plan = []
    for name, ids in stages.items():
        calls = cached = tokens = 0
        for qid in ids:
            if _is_abstention(items[qid].answer):
                raise ValueError(f"question {qid}: an 'I don't know' answer is never judged")
            for key, system, user in _fix_calls(items[qid]):
                if ctx.cache.get(key) is not None or key in seen:
                    cached += 1
                else:
                    seen.add(key)
                    calls += 1
                    tokens += estimate_tokens(system) + estimate_tokens(user)
        estimate = estimate_cost(FIX_MODEL, calls, tokens)
        plan.append(
            {
                "stage": name,
                "answers": len(ids),
                "calls": calls,
                "cached": cached,
                "input_tokens": tokens,
                "low_usd": estimate.low_usd,
                "high_usd": estimate.high_usd,
            }
        )
    return plan


def read_spend(out_dir: Path) -> dict[str, Any]:
    path = out_dir / FIX_SPEND_NAME
    if not path.exists():
        return {"cap_usd": FIX_CAP_USD, "entries": []}
    return _read_json(path)


def spent_so_far(out_dir: Path) -> float:
    return sum(entry["cost_usd"] for entry in read_spend(out_dir)["entries"])


def _record_spend(out_dir: Path, stage: str, judge: RevisedJudge) -> None:
    ledger = read_spend(out_dir)
    ledger["entries"].append(
        {
            "stage": stage,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "paid_calls": judge.calls,
            "cache_hits": judge.cache_hits,
            "input_tokens": judge.usage.input_tokens,
            "output_tokens": judge.usage.output_tokens,
            "cost_usd": judge.spent_usd() - judge.spent_before,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / FIX_SPEND_NAME, ledger)


def check_fix_cap(ctx: FixContext, stage: str) -> dict[str, Any]:
    """Refuse a stage unless what was spent, plus the high estimate of this stage and every later
    one, stays within the cap."""
    plan = fix_dry_run(ctx)
    remaining = plan[[p["stage"] for p in plan].index(stage) :]
    high = sum(p["high_usd"] for p in remaining)
    spent = spent_so_far(ctx.out_dir)
    if spent + high > FIX_CAP_USD:
        raise ValueError(
            f"spent ${spent:.4f} plus a high estimate of ${high:.4f} for the stages left "
            f"would pass the ${FIX_CAP_USD:.2f} cap"
        )
    return {"spent_usd": spent, "high_usd_left": high, "plan": plan}


def judge_items(items: Sequence[PageItem], judge: RevisedJudge) -> dict[str, dict[str, Any]]:
    """Judge each answer on both measures. "I don't know" answers are refused before any call."""
    for item in items:
        if _is_abstention(item.answer):
            raise ValueError(f"question {item.id}: an 'I don't know' answer is never judged")
    verdicts = {}
    for item in items:
        graded = judge.grade(item.question, item.reference, item.answer)
        checked = judge.check_faithfulness(item.question, item.passages, item.answer)
        verdicts[item.id] = {
            "correct": graded.correct,
            "correct_reason": graded.reason,
            "supported": checked.correct,
            "supported_reason": checked.reason,
        }
    return verdicts


def _paid_stage(
    ctx: FixContext, stage: str, ids: Sequence[str], invoke_factory: InvokeFactory
) -> dict[str, dict[str, Any]]:
    items = items_for(ctx, ids)
    usage = JudgeUsage()
    judge = RevisedJudge(
        FIX_MODEL,
        FIX_EFFORT,
        invoke_factory(usage),
        usage,
        ctx.cache,
        cap_usd=FIX_CAP_USD,
        spent_before=spent_so_far(ctx.out_dir),
    )
    try:
        return judge_items(items, judge)
    finally:
        _record_spend(ctx.out_dir, stage, judge)  # also when a call fails: the money is spent


def fix_agreement(
    ids: Sequence[str],
    labels: Mapping[str, Mapping[str, Any]],
    old: Mapping[str, Mapping[str, Any]],
    new: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Agreement with the labels for the old and the new judge, and the labeller's "no" marks
    the new judge marks "yes" (with how many of those the old judge had marked "no")."""
    result = {}
    for measure, label_key, old_key, new_key in (
        ("correctness", "correct", "judge_correct", "correct"),
        ("faithfulness", "supported", "judge_supported", "supported"),
    ):
        labeller_no = [i for i in ids if not labels[i][label_key]]
        new_yes = [i for i in labeller_no if new[i][new_key]]
        result[measure] = {
            "n": len(ids),
            "agree_old_judge": sum(labels[i][label_key] == old[i][old_key] for i in ids),
            "agree_new_judge": sum(labels[i][label_key] == new[i][new_key] for i in ids),
            "labeller_no": len(labeller_no),
            "new_judge_yes_on_labeller_no": len(new_yes),
            "of_which_old_judge_said_no": sum(1 for i in new_yes if not old[i][old_key]),
        }
    return result


def fix_design(ctx: FixContext, invoke_factory: InvokeFactory) -> dict[str, Any]:
    """Judge the 30 design answers. Reported for information; it decides nothing."""
    design, _ = ctx.split()
    check_fix_cap(ctx, "design")
    new = _paid_stage(ctx, "design", design, invoke_factory)
    result = {
        "stage": "design",
        "decides": False,
        "prompts": {"correctness": "v2", "faithfulness": "f2"},
        "ids": design,
        "agreement": fix_agreement(design, ctx.labels, ctx.old, new),
        "verdicts": new,
    }
    _write_json(ctx.out_dir / FIX_DESIGN_NAME, result)
    return result


def read_lock(out_dir: Path) -> dict[str, Any] | None:
    path = out_dir / FIX_LOCK_NAME
    return _read_json(path) if path.exists() else None


def fix_held_out(ctx: FixContext, invoke_factory: InvokeFactory) -> dict[str, Any]:
    """Judge the 20 held-out answers, exactly once, and apply the pass rule.

    A lock record is created (atomically) before the first call. If it already exists, whatever it
    says, the test is not run again.
    """
    _, held = ctx.split()
    if not (ctx.out_dir / FIX_DESIGN_NAME).exists():
        raise ValueError("the design stage has not been run")
    lock_path = ctx.out_dir / FIX_LOCK_NAME
    if lock_path.exists():
        raise HeldOutAlreadyRun(
            f"the held-out test was already started ({read_lock(ctx.out_dir)}); "
            "it is never run twice"
        )
    check_fix_cap(ctx, "held-out")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        with lock_path.open("x", encoding="utf-8") as f:
            f.write(json.dumps({"status": "started", "started_at": started}) + "\n")
    except FileExistsError:
        raise HeldOutAlreadyRun(
            "the held-out test was already started; it is never run twice"
        ) from None
    try:
        new = _paid_stage(ctx, "held-out", held, invoke_factory)
    except Exception as exc:
        _write_json(
            lock_path, {"status": "failed", "started_at": started, "error": type(exc).__name__}
        )
        raise
    agreement = fix_agreement(held, ctx.labels, ctx.old, new)
    passed = all(agreement[m]["agree_new_judge"] >= FIX_PASS_MARK for m in agreement)
    result = {
        "stage": "held-out",
        "decides": True,
        "prompts": {"correctness": "v2", "faithfulness": "f2"},
        "pass_mark": FIX_PASS_MARK,
        "passed": passed,
        "ids": held,
        "agreement": agreement,
        "verdicts": new,
    }
    _write_json(ctx.out_dir / FIX_HELD_OUT_NAME, result)
    _write_json(
        lock_path,
        {
            "status": "finished",
            "started_at": started,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "passed": passed,
            "correctness_agree": agreement["correctness"]["agree_new_judge"],
            "faithfulness_agree": agreement["faithfulness"]["agree_new_judge"],
        },
    )
    return result


def rejudge_summary(
    run: Mapping[str, Any], new: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Row 1's scores with the old judge and with the new one, over the answerable questions.

    CS: correct and every claim supported. U: an answer was given (not "I don't know") and it is
    unsupported. "I don't know" answers count as not correct and were never judged.
    """
    answerable = [r for r in run["results"] if not r["is_unanswerable"]]
    n = len(answerable)

    def scores(correct: Callable[[Any], bool], supported: Callable[[Any], bool]) -> dict[str, Any]:
        judged = [r for r in answerable if r["judged"]]
        c = sum(1 for r in judged if correct(r))
        f = sum(1 for r in judged if supported(r))
        cs = sum(1 for r in judged if correct(r) and supported(r))
        u = sum(1 for r in judged if not supported(r))
        return {
            "answerable": n,
            "judged": len(judged),
            "correct": c,
            "correct_rate": c / n,
            "supported": f,
            "faithfulness_rate": f / len(judged) if judged else None,
            "cs": cs,
            "cs_rate": cs / n,
            "u": u,
            "u_rate": u / n,
        }

    return {
        "old_judge": scores(lambda r: r["correct"], lambda r: r["faithful"]),
        "new_judge": scores(lambda r: new[r["id"]]["correct"], lambda r: new[r["id"]]["supported"]),
    }


# (commit hash, text of eval/notes/answers.md) as committed in HEAD. Replaced by a fake in tests.
HeadReader = Callable[[], tuple[str, str]]


def read_head() -> tuple[str, str]:
    """The HEAD commit and eval/notes/answers.md as committed there (not the working tree)."""
    root = EVAL_DIR.parent
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    notes = subprocess.run(
        ["git", "show", f"HEAD:{DECISION_NOTES}"], cwd=root, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return commit, notes


def check_lock_matches_result(ctx: FixContext, lock: Mapping[str, Any]) -> None:
    """Stop if the lock does not say what the held-out result file says, or what the pass mark
    gives for its counts: either file may have been edited."""
    path = ctx.out_dir / FIX_HELD_OUT_NAME
    if not path.exists():
        raise ValueError("the held-out result file is missing, so the lock cannot be checked")
    result = _read_json(path)
    counts = (
        result["agreement"]["correctness"]["agree_new_judge"],
        result["agreement"]["faithfulness"]["agree_new_judge"],
    )
    recomputed = all(c >= FIX_PASS_MARK for c in counts)
    found = (lock.get("passed"), lock.get("correctness_agree"), lock.get("faithfulness_agree"))
    if found != (result["passed"], *counts) or result["passed"] != recomputed:
        raise ValueError(
            "the held-out lock does not match the held-out result; it may have been edited"
        )


def fix_rejudge(
    ctx: FixContext,
    invoke_factory: InvokeFactory,
    *,
    accept_failed_calibration: bool = False,
    head_reader: HeadReader = read_head,
) -> dict[str, Any]:
    """Judge all of row 1's judged answers with v2 and f2.

    Only after a passed held-out test, or, when the test failed, with
    ``accept_failed_calibration`` and the decision to continue committed in eval/notes/answers.md.
    The lock is never written here: it keeps saying what the held-out test gave. An override is
    recorded in its own file, with the time and the commit.
    """
    lock = read_lock(ctx.out_dir)
    refused = "row 1 is judged again only after the held-out test is recorded as passed"
    if lock is None or lock.get("status") != "finished":
        raise ValueError(refused)
    passed = lock.get("passed") is True
    if not passed and not accept_failed_calibration:
        raise ValueError(refused)
    check_lock_matches_result(ctx, lock)
    override = None
    if not passed:
        commit, notes = head_reader()
        if DECISION_HEADING not in notes:
            raise ValueError(
                "the decision to continue after the failed calibration is not committed in "
                f"{DECISION_NOTES}"
            )
        override = {
            "accepted_failed_calibration": True,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": commit,
            "decision_heading": DECISION_HEADING,
            "lock": dict(lock),
        }
    ids = ctx.all_judged()
    check_fix_cap(ctx, "rejudge")
    if override is not None:
        path = ctx.out_dir / FIX_OVERRIDE_NAME
        record = _read_json(path) if path.exists() else {"entries": []}
        record["entries"].append(override)
        _write_json(path, record)
    new = _paid_stage(ctx, "rejudge", ids, invoke_factory)
    result = {
        "stage": "rejudge",
        "prompts": {"correctness": "v2", "faithfulness": "f2"},
        "model": FIX_MODEL,
        "reasoning_effort": FIX_EFFORT,
        "held_out_passed": passed,
        "override": override,
        "summary": rejudge_summary(ctx.run, new),
        "verdicts": new,
    }
    _write_json(ctx.out_dir / ROW1_REJUDGED_NAME, result)
    return result


def _print_fix_plan(plan: Sequence[Mapping[str, Any]], spent: float) -> None:
    for p in plan:
        print(
            f"{p['stage']}: {p['answers']} answers, {p['calls']} new calls ({p['cached']} free), "
            f"{p['input_tokens']:,} input tokens, ${p['low_usd']:.4f} to ${p['high_usd']:.4f}"
        )
    low = sum(p["low_usd"] for p in plan)
    high = sum(p["high_usd"] for p in plan)
    print(f"total: ${low:.4f} to ${high:.4f}; spent so far ${spent:.4f}; cap ${FIX_CAP_USD:.2f}")


def _print_fix_agreement(agreement: Mapping[str, Mapping[str, int]]) -> None:
    for measure, a in agreement.items():
        print(
            f"{measure}: new judge agrees on {a['agree_new_judge']} of {a['n']} "
            f"(old judge {a['agree_old_judge']}); of the labeller's {a['labeller_no']} 'no' marks, "
            f"the new judge says 'yes' on {a['new_judge_yes_on_labeller_no']} "
            f"({a['of_which_old_judge_said_no']} of them were 'no' from the old judge)"
        )


def load_fix_context(args: argparse.Namespace) -> FixContext:
    from eval.datasets import load_datasets

    labels = {x["id"]: x for x in _read_json(args.labels)["labels"]}
    old = {x["id"]: x for x in _read_json(args.verdicts)["items"]}
    questions = {q.id: (q.question, q.expected_answer or "") for q in load_datasets(DATASETS)}
    return FixContext(
        run=_read_json(args.run_file),
        labels=labels,
        old=old,
        questions=questions,
        fetch_texts=fetch_chunk_texts,
        cache=JudgeCache(args.judge_cache),
        out_dir=args.out_dir,
    )


def _real_invoke_factory() -> InvokeFactory:
    from src.common.config import get_settings

    key = get_settings().openai_api_key
    if key is None:
        raise JudgeError("OPENAI_API_KEY is not set in .env")
    return lambda usage: make_openai_invoke(FIX_MODEL, FIX_EFFORT, key, usage)


def run_fix_stage(
    ctx: FixContext,
    stage: str,
    yes: bool,
    invoke_factory: InvokeFactory | None,
    accept_failed_calibration: bool = False,
) -> int:
    """The fix command. Without --yes a paid stage only prints its plan and sends nothing."""
    if accept_failed_calibration and stage != "rejudge":
        raise ValueError("--accept-failed-calibration is only for the rejudge stage")
    if stage == "dry-run" or not yes:
        _print_fix_plan(fix_dry_run(ctx), spent_so_far(ctx.out_dir))
        if stage != "dry-run":
            print(f"Nothing was sent. Add --yes to run the {stage} stage.")
        return 0
    factory = invoke_factory or _real_invoke_factory()
    if stage == "design":
        result = fix_design(ctx, factory)
        _print_fix_agreement(result["agreement"])
        print("Design set: for information only; it decides nothing.")
    elif stage == "held-out":
        result = fix_held_out(ctx, factory)
        _print_fix_agreement(result["agreement"])
        print(
            f"Held-out test (pass mark {FIX_PASS_MARK} of 20 on both):",
            "PASS" if result["passed"] else "FAIL",
        )
    else:
        result = fix_rejudge(ctx, factory, accept_failed_calibration=accept_failed_calibration)
        for name, sc in result["summary"].items():
            print(
                f"{name}: correct {sc['correct']} of {sc['answerable']}, CS {sc['cs']} "
                f"({sc['cs_rate']:.3f}), U {sc['u']} ({sc['u_rate']:.3f}), supported "
                f"{sc['supported']} of {sc['judged']}"
            )
    print(f"Spent on the judge fix so far: ${spent_so_far(ctx.out_dir):.4f} of ${FIX_CAP_USD:.2f}")
    return 0


# --- command line ------------------------------------------------------------------------------


# --- the hand check of row 10 ---------------------------------------------------------------------
#
# Never carried out: the page was built, but no answer was labelled, so eval/row10_hand_labels.json
# does not exist. This code reproduces no published result, and the app does not use it. It is kept
# as the record of what was set up (eval/notes/answers.md, "Row 10: hand check not carried out").
#
# The rule is written in eval/notes/answers.md, "Row 10: hand check before the decision is final",
# and was committed before any label was made. Only the answerable questions whose
# correct-and-supported status differs between row 1 (judged with v2/f2) and row 10 are labelled,
# both rows' answers to each. The page never shows a row name, a question id, a verdict, a judge
# reason or a claims list.

HAND_DIR = CALIBRATION_DIR / "row10_hand_check"  # ignored by git
HAND_LABELS_FILE = EVAL_DIR / "row10_hand_labels.json"  # never made
ROW10_FULL_FILE = RESULTS_DIR / "20261204T173323Z_golden+financebench_graph-citation-full.json"
HAND_ROWS = ("row1", "row10")
HAND_ORDER_SEED = 20261205  # the page order (a first page on seed 20261201 was discarded)
HAND_JUDGE_MODEL = "gpt-6-luna"  # the revised judge, as in eval/run.py
HAND_JUDGE_EFFORT = "none"
HAND_PAGE_NAME = "hand_check_page.html"
HAND_KEY_NAME = "hand_check_key.json"  # which page item is which (question, row): never on the page
HAND_REPORT_NAME = "hand_check_report.json"
HAND_TITLE = "Labelling: hand check"
HAND_MARKS_FORMAT = "hand-check-marks-v0"
HAND_MARKS_FILE = "hand_check_marks.json"
HAND_LABELS_VERSION = "row10-hand-v0"
HAND_MAX_FALL = 3  # rule 1, first part: corrected row 10 CS at most 3 questions below row 1's
HAND_MIN_INTERVAL_LOW = -0.050  # rule 1, second part: compared unrounded, must be above
HAND_INFO_LINE = 78  # the old absolute line: reported for information only
# Words that name a row, a run or a prompt version. None may appear on the page outside the
# question, reference, answer and passage texts.
HAND_ROW_WORDS = ("naive", "graph", "citation", "pilot", "row 1", "row 10", "row1", "row10")
HAND_PROMPT_WORDS = ("v1", "v2", "f1", "f2")


def _cs(a: JudgedAnswer | None) -> bool:
    """Correct and supported by the judge; "I don't know" (no judged answer) is never."""
    return a is not None and a.judge_correct and a.judge_supported


def hand_rows(
    row1_run: Mapping[str, Any], rejudged: Mapping[str, Any], row10_run: Mapping[str, Any]
) -> tuple[list[str], dict[str, dict[str, JudgedAnswer]]]:
    """The answerable question ids, and each row's judged answers by question id.

    Row 1's verdicts are the v2/f2 ones from the re-judge, not the v1 ones in its score file.
    """
    row1 = rejudged_row1(row1_run, rejudged)
    row10 = {a.id: a for a in judged_answers(row10_run)}
    answerable = sorted(r["id"] for r in row10_run["results"] if not r["is_unanswerable"])
    if answerable != sorted(r["id"] for r in row1_run["results"] if not r["is_unanswerable"]):
        raise ValueError("row 1 and row 10 do not have the same answerable questions")
    return answerable, {"row1": row1, "row10": row10}


def hand_cs(answerable: Sequence[str], answers: Mapping[str, JudgedAnswer]) -> dict[str, float]:
    return {q: float(_cs(answers.get(q))) for q in answerable}


def differing_questions(
    answerable: Sequence[str], rows: Mapping[str, Mapping[str, JudgedAnswer]]
) -> list[str]:
    """The questions whose correct-and-supported status differs between the two rows."""
    return [q for q in answerable if _cs(rows["row1"].get(q)) != _cs(rows["row10"].get(q))]


def hand_order(
    questions: Sequence[str],
    rows: Mapping[str, Mapping[str, JudgedAnswer]],
    seed: int = HAND_ORDER_SEED,
) -> list[tuple[str, str]]:
    """(question id, row) in page order: an exactly balanced split, as written in the notes.

    Each question has one answer in each half. A draw on the seed chooses which half of the
    questions show their row 1 answer in the first half (the others show their row 10 answer
    there); each half is then shuffled by the same generator. So each half holds exactly as many
    answers from one row as from the other, and the order says nothing about the row. Every
    question needs an answer from both rows ("I don't know" is never labelled).
    """
    ordered = sorted(questions)
    for q in ordered:
        if any(q not in rows[row] for row in HAND_ROWS):
            raise ValueError(f"question {q}: one row has no answer to label")
    if len(ordered) % 2:
        raise ValueError("an odd number of questions cannot be split evenly")
    rng = random.Random(seed)
    row1_first = set(rng.sample(ordered, len(ordered) // 2))
    first = [(q, "row1" if q in row1_first else "row10") for q in ordered]
    second = [(q, "row10" if q in row1_first else "row1") for q in ordered]
    rng.shuffle(first)
    rng.shuffle(second)
    return first + second


def hand_balance_ok(order: Sequence[tuple[str, str]]) -> bool:
    """True if each half holds each question once and exactly half its answers from each row."""
    half = len(order) // 2
    first, second = order[:half], order[half:]
    if len(order) % 2 or half % 2:
        return False
    if sorted(q for q, _ in first) != sorted(q for q, _ in second):
        return False
    if len({q for q, _ in first}) != half:
        return False
    if any((q, row) in first for q, row in second):
        return False
    return all(
        sum(row == wanted for _, row in part) == half // 2
        for part in (first, second)
        for wanted in HAND_ROWS
    )


def hand_item_id(position: int) -> str:
    return f"h{position + 1:02d}"


def hand_leak_counts(
    page: str, items: Sequence[PageItem], secrets: Mapping[str, Sequence[str]]
) -> dict[str, int]:
    """How often each kind of secret appears on the page outside the shown texts. All must be 0.

    The page's data must hold exactly the shown items: their opaque ids and their question,
    reference, answer and passage texts, and nothing else. The shown texts (and the data's own
    storage key) are then blanked, and every secret is counted in what is left: the template, the
    guide and the data's structure.
    """
    data = read_page_data(page)
    if set(data) != {"key", "marksFormat", "items"}:
        raise ValueError("the page data has missing or unexpected fields")
    expected = [
        {
            "id": i.id,
            "question": i.question,
            "reference": i.reference,
            "answer": i.answer,
            "passages": list(i.passages),
        }
        for i in items
    ]
    if data["items"] != expected:
        raise ValueError("the page items are not exactly the shown texts")
    blank = {
        "key": "",
        "marksFormat": data["marksFormat"],
        "items": [
            {
                "id": i.id,
                "question": "",
                "reference": "",
                "answer": "",
                "passages": [""] * len(i.passages),
            }
            for i in items
        ],
    }
    match = re.search(
        r'(<script id="page-data" type="application/json">)(.*?)(</script>)', page, re.DOTALL
    )
    assert match is not None  # read_page_data found it
    rest = page[: match.start(2)] + _safe_json(blank) + page[match.end(2) :]
    lowered = rest.lower()
    return {
        kind: sum(lowered.count(s.lower()) for s in values if s) for kind, values in secrets.items()
    }


def hand_secrets(
    row1_run: Mapping[str, Any],
    rejudged: Mapping[str, Any],
    row10_run: Mapping[str, Any],
    order: Sequence[tuple[str, str]],
) -> dict[str, list[str]]:
    """What must never be on the page, for the labelled questions."""
    labelled = {q for q, _ in order}
    reasons: list[str] = []
    for r in row10_run["results"]:
        if r["id"] in labelled:
            reasons += [r.get("judge_reason") or "", r.get("faithfulness_reason") or ""]
    for q in labelled:
        v = rejudged["verdicts"].get(q, {})
        reasons += [v.get("correct_reason") or "", v.get("supported_reason") or ""]
    claims = [
        c["claim"]
        for r in row10_run["results"]
        if r["id"] in labelled
        for c in r.get("citations", [])
    ]
    return {
        "question ids": sorted(labelled),
        "judge reasons": reasons,
        "claims": [*claims, '"claims"', '"source"'],
        "row and run names": list(HAND_ROW_WORDS),
        "prompt versions": list(HAND_PROMPT_WORDS),
    }


def hand_prepare(
    row1_run: Mapping[str, Any],
    rejudged: Mapping[str, Any],
    row10_run: Mapping[str, Any],
    *,
    questions: Mapping[str, tuple[str, str]],
    fetch_texts: FetchTexts,
    cache: JudgeCache,
    out_dir: Path,
) -> dict[str, Any]:
    """Build the hand-check page and its key file. Nothing is written unless every check passes."""
    answerable, rows = hand_rows(row1_run, rejudged, row10_run)
    differing = differing_questions(answerable, rows)
    order = hand_order(differing, rows)
    if not order:
        raise ValueError("no answer to label")
    if not hand_balance_ok(order):
        raise ValueError("balance check failed")
    by_item = {hand_item_id(n): rows[row][q] for n, (q, row) in enumerate(order)}
    item_questions = {hand_item_id(n): questions[q] for n, (q, _) in enumerate(order)}
    workspaces = {c: WORKSPACES[a.dataset] for a in by_item.values() for c in a.chunk_ids}
    texts = fetch_texts(sorted(workspaces), workspaces)
    items = page_items(list(by_item), by_item, item_questions, texts)
    check_against_judge_cache(
        items, by_item, cache, HAND_JUDGE_MODEL, HAND_JUDGE_EFFORT, revised=True
    )
    key_items = [
        {"id": hand_item_id(n), "question_id": q, "row": row} for n, (q, row) in enumerate(order)
    ]
    sample_key = hashlib.sha256(json.dumps(key_items).encode("utf-8")).hexdigest()[:16]
    page = build_page(
        items,
        sample_key,
        title=HAND_TITLE,
        marks_format=HAND_MARKS_FORMAT,
        marks_file=HAND_MARKS_FILE,
    )
    leaks = hand_leak_counts(page, items, hand_secrets(row1_run, rejudged, row10_run, order))
    if any(leaks.values()):
        raise ValueError(f"the page would show what it must not: {leaks}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / HAND_KEY_NAME, {"seed": SEED, "sample_key": sample_key, "items": key_items}
    )
    (out_dir / HAND_PAGE_NAME).write_text(page, encoding="utf-8")
    return {
        "questions": len(differing),
        "items": len(items),
        "matched": len(items),
        "halves": 2,
        "passages": len(workspaces),
        "leaks": leaks,
    }


def hand_labels_document(
    marks: Sequence[Mapping[str, Any]], key: Mapping[str, Any]
) -> dict[str, Any]:
    """The committed marks, with the key resolved: question id, row, two marks, a reason word."""
    where = {k["id"]: (k["question_id"], k["row"]) for k in key["items"]}
    labels = [
        {
            "question_id": where[m["id"]][0],
            "row": where[m["id"]][1],
            "correct": m["correct"],
            "supported": m["supported"],
            "reason": m["reason"],
        }
        for m in marks
    ]
    labels.sort(key=lambda m: (m["question_id"], HAND_ROWS.index(m["row"])))
    return {"version": HAND_LABELS_VERSION, "seed": SEED, "labels": labels}


def hand_rule_holds(row1_cs: int, row10_cs: int, interval_low: float) -> dict[str, bool]:
    """Rule 1 on the corrected numbers, both parts compared unrounded."""
    return {
        "fall": row1_cs - row10_cs <= HAND_MAX_FALL,
        "interval": interval_low > HAND_MIN_INTERVAL_LOW,
    }


def hand_score(
    labels: Mapping[str, Any],
    row1_run: Mapping[str, Any],
    rejudged: Mapping[str, Any],
    row10_run: Mapping[str, Any],
    calibration_labels: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Corrected CS for each row, the paired change and rule 1; rules 2 to 5 as measured."""
    answerable, rows = hand_rows(row1_run, rejudged, row10_run)
    differing = differing_questions(answerable, rows)
    wanted = {(q, row) for q, row in hand_order(differing, rows)}
    marks = {(m["question_id"], m["row"]): m for m in labels["labels"]}
    if set(marks) != wanted or len(marks) != len(labels["labels"]):
        raise ValueError("the labels are not exactly the answers the hand check labels")
    corrected = {row: hand_cs(answerable, rows[row]) for row in HAND_ROWS}
    judge_cs = {row: dict(values) for row, values in corrected.items()}
    for (q, row), m in marks.items():
        corrected[row][q] = float(m["correct"] and m["supported"])
    change = paired_bootstrap(corrected["row1"], corrected["row10"])
    totals = {row: int(sum(corrected[row].values())) for row in HAND_ROWS}
    rule1 = hand_rule_holds(totals["row1"], totals["row10"], change.low)
    measured = row10_run["diagnostics"]["row10"]["rule"]["checks"]
    others = {name: bool(measured[name]) for name in measured if name != "cs"}
    agree = {
        row: sum(
            (m["correct"] and m["supported"]) == bool(judge_cs[row][q])
            for (q, r), m in marks.items()
            if r == row
        )
        for row in HAND_ROWS
    }
    earlier = None
    if calibration_labels is not None:
        old = {m["id"]: m for m in calibration_labels["labels"]}
        both = [(q, m) for (q, row), m in marks.items() if row == "row1" and q in old]
        earlier = {
            "answers": len(both),
            "correct_same": sum(m["correct"] == old[q]["correct"] for q, m in both),
            "supported_same": sum(m["supported"] == old[q]["supported"] for q, m in both),
        }
    return {
        "answerable": len(answerable),
        "questions": len(differing),
        "labelled": len(marks),
        "judge_cs": {row: int(sum(judge_cs[row].values())) for row in HAND_ROWS},
        "corrected_cs": totals,
        "fall": totals["row1"] - totals["row10"],
        "change": {
            "mean": change.mean_difference,
            "low": change.low,
            "high": change.high,
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
        },
        "rule1": rule1,
        "rules_2_to_5": others,
        "kept": all(rule1.values()) and all(others.values()),
        "info_row10_cs_against_78": totals["row10"] >= HAND_INFO_LINE,
        "marks_agree_with_judge": agree,
        "earlier_calibration_marks": earlier,
    }


def _hand_files(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    return _read_json(args.row1_file), _read_json(args.rejudged), _read_json(args.row10_file)


def run_hand_check(args: argparse.Namespace) -> int:
    """The three hand-check steps. Prints counts and question ids only, never text."""
    out_dir = args.out_dir
    if args.step == "prepare":
        from eval.datasets import load_datasets

        questions = {q.id: (q.question, q.expected_answer or "") for q in load_datasets(DATASETS)}
        counts = hand_prepare(
            *_hand_files(args),
            questions=questions,
            fetch_texts=fetch_chunk_texts,
            cache=JudgeCache(args.judge_cache),
            out_dir=out_dir,
        )
        print(
            f"{counts['questions']} questions differ; {counts['items']} answers to label; "
            f"{counts['matched']} of {counts['items']} items match the judge cache "
            f"({counts['passages']} passages read)."
        )
        print("balance check: pass")  # it stopped above otherwise; nothing from the key is shown
        print(f"{counts['items']} items in {counts['halves']} halves")
        print("found on the page outside the shown texts:", counts["leaks"])
        print(f"Wrote {HAND_PAGE_NAME} and {HAND_KEY_NAME} to {out_dir}")
    elif args.step == "import-marks":
        if args.marks is None:
            raise ValueError("give the marks file downloaded from the page")
        out = args.labels
        if out.exists():
            raise ValueError(f"{out} already exists; it is not overwritten")
        key = _read_json(out_dir / HAND_KEY_NAME)
        sample = [k["id"] for k in key["items"]]
        marks = parse_marks(_read_json(args.marks), sample, marks_format=HAND_MARKS_FORMAT)
        _write_json(out, hand_labels_document(marks, key))
        print(f"Wrote {len(marks)} labels to {out}")
    else:
        result = hand_score(
            _read_json(args.labels),
            *_hand_files(args),
            calibration_labels=_read_json(LABELS_FILE) if LABELS_FILE.exists() else None,
        )
        c, ch = result["corrected_cs"], result["change"]
        print(f"{result['labelled']} labels on {result['questions']} questions")
        n = result["answerable"]
        print(f"corrected CS: row 1 {c['row1']} of {n}, row 10 {c['row10']} of {n}")
        print(f"fall: {result['fall']} (at most {HAND_MAX_FALL}): {result['rule1']['fall']}")
        print(
            f"paired change {ch['mean']:+.4f}, 95% interval {ch['low']:+.4f} to {ch['high']:+.4f}; "
            f"lower end above {HAND_MIN_INTERVAL_LOW}: {result['rule1']['interval']}"
        )
        print("rules 2 to 5 as measured:", result["rules_2_to_5"])
        print("decision:", "KEPT" if result["kept"] else "DROPPED")
        print(
            f"for information: row 10 corrected CS at least {HAND_INFO_LINE}:",
            result["info_row10_cs_against_78"],
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / HAND_REPORT_NAME, result)
    return 0


# --- row 11, part 1: the free stage and the checking model's calibration ------------------------
#
# The settings are in eval/notes/answers.md, "Row 11: settings fixed before any call". The free
# stage applies the checks with no model to row 10's saved answers; the calibration asks the
# checking model about the 50 hand-labelled row 1 answers. Both print counts and question ids only.

ROW11_DIR = RESULTS_DIR / "row11"  # ignored by git
ROW11_SPEND_FILE = RESULTS_DIR / "row11_spend.json"
ROW11_CAPS_USD = {"calibration": 0.05, "substitute": 0.10}
FREE_STAGE_NAME = "free_stage.json"
CHECK_OUTPUT_TOKENS_LOW = 50  # the low cost estimate: a short JSON verdict


def rejudged_row1(
    row1_run: Mapping[str, Any], rejudged: Mapping[str, Any]
) -> dict[str, JudgedAnswer]:
    """Row 1's judged answers with the v2/f2 verdicts of the re-judge, by question id."""
    verdicts = rejudged["verdicts"]
    answers = {}
    for a in judged_answers(row1_run):
        v = verdicts[a.id]
        answers[a.id] = JudgedAnswer(
            a.id, a.dataset, a.answer, a.chunk_ids, bool(v["correct"]), bool(v["supported"])
        )
    return answers


def _checked_items(
    ids: Sequence[str],
    answers: Mapping[str, JudgedAnswer],
    *,
    questions: Mapping[str, tuple[str, str]],
    fetch_texts: FetchTexts,
    cache: JudgeCache,
) -> list[PageItem]:
    """Each answer with its question, reference and passages, read from the database read-only
    and checked against the revised judge's own cache keys: the exact text the judge saw."""
    workspaces = {c: WORKSPACES[answers[q].dataset] for q in ids for c in answers[q].chunk_ids}
    texts = fetch_texts(sorted(workspaces), workspaces)
    items = page_items(list(ids), answers, questions, texts)
    check_against_judge_cache(
        items, answers, cache, HAND_JUDGE_MODEL, HAND_JUDGE_EFFORT, revised=True
    )
    return items


def row10_claims(row10_run: Mapping[str, Any]) -> dict[str, list[Claim]]:
    return {
        r["id"]: [Claim(c["claim"], int(c["source"])) for c in r.get("citations", [])]
        for r in row10_run["results"]
    }


def free_stage(
    row10_run: Mapping[str, Any],
    *,
    questions: Mapping[str, tuple[str, str]],
    fetch_texts: FetchTexts,
    cache: JudgeCache,
    dry_run: bool,
) -> dict[str, Any]:
    """Apply the checks with no model to row 10's answers that are not "I don't know"."""
    answers = {a.id: a for a in judged_answers(row10_run)}
    claims = row10_claims(row10_run)
    plan = {
        "answers": len(answers),
        "claims": sum(len(claims[q]) for q in answers),
        "passages": len({c for a in answers.values() for c in a.chunk_ids}),
    }
    if dry_run:
        return plan
    items = _checked_items(
        sorted(answers), answers, questions=questions, fetch_texts=fetch_texts, cache=cache
    )
    flags = {i.id: not all(free_checks(claims[i.id], i.passages)) for i in items}
    categories = {q: answers[q].group for q in answers}
    counts = flag_counts(flags, categories)
    totals = {c: sum(1 for g in categories.values() if g == c) for c in counts}
    return {
        **plan,
        "totals": totals,
        "flagged": counts,
        "flagged_ids": {
            c: sorted(q for q, f in flags.items() if f and categories[q] == c) for c in counts
        },
        "stop_rule_1": {
            "correct_supported_flagged": counts["correct_supported"],
            "allowed": STOP_RULE_1_MAX_CS_FLAGS,
            "stops": stop_rule_1(counts["correct_supported"]),
        },
    }


def read_row11_spend(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"caps_usd": ROW11_CAPS_USD, "entries": []}
    return _read_json(path)


def row11_spent(path: Path, stage: str) -> float:
    return sum(e["cost_usd"] for e in read_row11_spend(path)["entries"] if e["stage"] == stage)


def record_row11_spend(path: Path, entry: Mapping[str, Any]) -> None:
    ledger = read_row11_spend(path)
    ledger["entries"].append(dict(entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, ledger)


def calibration_file(out_dir: Path, model: str) -> Path:
    return out_dir / f"check_calibration_{model}.json"


def check_calibration(
    labels: Mapping[str, Any],
    row1_run: Mapping[str, Any],
    rejudged: Mapping[str, Any],
    *,
    questions: Mapping[str, tuple[str, str]],
    fetch_texts: FetchTexts,
    cache: JudgeCache,
    model: str,
    make_llm: Callable[[str], Any],
    encoder: Any,
    out_dir: Path,
    spend_file: Path,
    dry_run: bool,
    yes: bool,
) -> int:
    """Ask the checking model about the 50 labelled answers and apply the pass mark.

    Prints the plan first (calls, tokens, cost range, cap). Sends nothing on --dry-run or without
    --yes. Each call is sent once; the cap is checked before every call; the first API error stops
    the run; the money spent is recorded even then. A calibration is never run twice.
    """
    from eval.answer_cache import BudgetExceeded
    from eval.run import CappedAnswerLLM
    from src.generation.llm import LLMError, llm_cost_usd

    require_checking_model(model)
    if llm_cost_usd(model, 0, 0) is None:
        raise ValueError(f"no known price for {model}, so the cap cannot be enforced")
    stage = "calibration" if model == CHECK_MODEL else "substitute"
    cap = ROW11_CAPS_USD[stage]
    result_path = calibration_file(out_dir, model)
    if result_path.exists():
        raise ValueError(f"{result_path.name} already exists: a calibration is never run twice")

    marks = labels["labels"]
    if len(marks) != CALIBRATION_SIZE:
        raise ValueError(f"the labels file has {len(marks)} labels, not {CALIBRATION_SIZE}")
    answers = rejudged_row1(row1_run, rejudged)
    ids = [m["id"] for m in marks]
    items = _checked_items(ids, answers, questions=questions, fetch_texts=fetch_texts, cache=cache)
    prompts = [build_check_prompt(i.question, i.passages, i.answer, []) for i in items]
    tokens = sum(len(encoder.encode(s)) + len(encoder.encode(u)) for s, u in prompts)
    n = len(prompts)
    low = llm_cost_usd(model, tokens, n * CHECK_OUTPUT_TOKENS_LOW) or 0.0
    high = llm_cost_usd(model, tokens, n * MAX_ANSWER_TOKENS) or 0.0
    spent_before = row11_spent(spend_file, stage)
    print(
        f"row 11 {stage} ({model}, effort {CHECK_EFFORT}, prompt {CHECK_PROMPT_VERSION}): "
        f"{n} calls, {tokens:,} input tokens: ${low:.4f} to ${high:.4f}; "
        f"spent on this stage so far ${spent_before:.4f}; cap ${cap:.2f}"
    )
    if dry_run:
        print("nothing was sent and no file was written")
        return 0
    if not yes:
        print("add --yes to send these calls")
        return 2

    llm = CappedAnswerLLM(make_llm(model), encoder, cap_usd=cap, spent_before=spent_before)
    pairs: list[tuple[bool, CheckResult | None]] = []
    seconds: list[float] = []
    outcome = 0
    try:
        for (system, user), mark in zip(prompts, marks, strict=True):
            started = time.perf_counter()
            reply = llm.generate_json(system, user, CHECK_SCHEMA, CHECK_SCHEMA_NAME)
            seconds.append(time.perf_counter() - started)
            pairs.append((bool(mark["supported"]), parse_check_reply(reply.text, 0)))
    except BudgetExceeded as exc:
        print(f"stopped: {exc}; nothing was retried")
        outcome = 2
    except LLMError as exc:
        print(f"stopped: checking model error: {exc}; nothing was retried")
        outcome = 2
    finally:
        record_row11_spend(
            spend_file,
            {
                "stage": stage,
                "model": model,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "calls": llm.calls,
                "input_tokens": llm.input_tokens,
                "output_tokens": llm.output_tokens,
                "cost_usd": round(llm.spent, 6),
            },
        )
    if outcome:
        return outcome

    result = calibration_result(pairs)
    mean_seconds = sum(seconds) / len(seconds)
    result.update(
        {
            "model": model,
            "reasoning_effort": CHECK_EFFORT,
            "prompt_version": CHECK_PROMPT_VERSION,
            "mean_seconds_per_call": round(mean_seconds, 3),
            "projected_mean_latency_s": round(projected_latency(mean_seconds), 3),
            "stop_rule_2_stops": stop_rule_2(mean_seconds),
            "spent_usd": round(llm.spent, 6),
            "checks": [
                {"id": qid, "check": None if c is None else c.answer_supported}
                for qid, (_, c) in zip(ids, pairs, strict=True)
            ],
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(result_path, result)
    counts = result["label_check"]
    print(
        f"agreement on supported: {result['agree']} of {result['answers']} "
        f"(pass mark {CALIBRATION_PASS_MARK}): {'PASS' if result['passed'] else 'FAIL'}"
    )
    print(
        "label/check: yes/yes {yes_yes}, yes/no {yes_no}, no/yes {no_yes}, no/no {no_no}, "
        "failed checks {failed}".format(**counts)
    )
    print(
        f"mean time per call {mean_seconds:.2f} s; projected mean latency "
        f"{result['projected_mean_latency_s']:.2f} s (stop rule 2 line {MAX_MEAN_LATENCY_S} s): "
        f"{'STOPS' if result['stop_rule_2_stops'] else 'holds'}"
    )
    print(f"spent ${llm.spent:.4f} of ${cap:.2f}; wrote {result_path}")
    return 0


def run_row11(args: argparse.Namespace) -> int:
    from eval.datasets import load_datasets

    questions = {q.id: (q.question, q.expected_answer or "") for q in load_datasets(DATASETS)}
    cache = JudgeCache(args.judge_cache)
    if args.step == "free-stage":
        result = free_stage(
            _read_json(args.row10_file),
            questions=questions,
            fetch_texts=fetch_chunk_texts,
            cache=cache,
            dry_run=args.dry_run,
        )
        print(
            f"row 11 free stage (no model, $0): {result['answers']} answers, "
            f"{result['claims']} claims, {result['passages']} passages to read (read-only)"
        )
        if args.dry_run:
            print("nothing was read from the database and no file was written")
            return 0
        print("answers by row 10's judge category:", result["totals"])
        print("flagged by the checks with no model:", result["flagged"])
        for category, ids in result["flagged_ids"].items():
            if ids:
                print(f"  {category}: {', '.join(ids)}")
        rule = result["stop_rule_1"]
        print(
            f"stop rule 1: {rule['correct_supported_flagged']} correct-and-supported answers "
            f"flagged (at most {rule['allowed']}): {'STOPS' if rule['stops'] else 'holds'}"
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.out_dir / FREE_STAGE_NAME, result)
        return 2 if rule["stops"] else 0

    from src.common.config import get_settings
    from src.generation.llm import OpenAILLM
    from src.ingestion.chunking import TiktokenEncoder

    def make_llm(model: str) -> Any:
        key = get_settings().openai_api_key
        if key is None:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        return OpenAILLM(key, model, CHECK_EFFORT, max_retries=0)

    return check_calibration(
        _read_json(args.labels),
        _read_json(args.row1_file),
        _read_json(args.rejudged),
        questions=questions,
        fetch_texts=fetch_chunk_texts,
        cache=cache,
        model=args.model,
        make_llm=make_llm,
        encoder=TiktokenEncoder(),
        out_dir=args.out_dir,
        spend_file=args.spend_file,
        dry_run=args.dry_run,
        yes=args.yes,
    )


# --- row 12, part one: the router's free checks ($0, no model, reads only) ------------------------

ROW12_DIR = RESULTS_DIR / "row12"  # ignored by git
ROW12_FREE_NAME = "free_checks.json"
CONTROL_KS = (5, 10, 15)  # row 10's top 5, and the control's top 10 and top 15

# The top-15 chunks of each answerable question, by question id (vector search, stored vectors).
SearchTop = Callable[[Sequence[Any], int], Mapping[str, Sequence[Any]]]


def _mean4(values: Sequence[float]) -> float | None:
    return round(math.fsum(values) / len(values), 4) if values else None


def row12_free_checks(
    questions: Sequence[Any], row10_run: Mapping[str, Any], *, search_top: SearchTop
) -> dict[str, Any]:
    """The router counts, the ceiling and its stop rule, and the top-10 and top-15 control.

    Counts and ratios only: no question text is kept or printed.
    """
    from eval.experiments.route import COMPLEX, SIMPLE, matched_rules
    from eval.metrics import (
        ROW12_CEILING_MIN,
        recall_at_k,
        row12_ceiling,
        row12_ceiling_stops,
    )

    router: dict[str, Any] = {
        "all": {COMPLEX: 0, SIMPLE: 0},
        "by_set": {},
        "by_type": {},
        "by_rule": {"question_marks": 0, "years": 0, "words": 0, "length": 0},
    }
    complex_ids = set()
    for q in questions:
        rules = matched_rules(q.question)
        kind = COMPLEX if rules else SIMPLE
        if rules:
            complex_ids.add(q.id)
        for name in rules:
            router["by_rule"][name] += 1
        router["all"][kind] += 1
        for group, key in (("by_set", q.dataset), ("by_type", q.type)):
            router[group].setdefault(key, {COMPLEX: 0, SIMPLE: 0})[kind] += 1

    answerable = [q for q in questions if not q.is_unanswerable]
    row10_recall = {r["id"]: r["recall"] for r in row10_run["results"] if not r["is_unanswerable"]}
    if set(row10_recall) != {q.id for q in answerable}:
        raise ValueError("row 10's score file does not hold exactly the answerable questions")
    ceiling = row12_ceiling(row10_recall, complex_ids)

    found = search_top(answerable, max(CONTROL_KS))
    recall: dict[int, dict[str, float]] = {k: {} for k in CONTROL_KS}
    for q in answerable:
        chunks = found[q.id]
        for k in CONTROL_KS:
            recall[k][q.id] = recall_at_k(q.document, q.pages, chunks, k)
    differs = sum(recall[5][q] != r for q, r in row10_recall.items())

    def means(ids: Sequence[str]) -> dict[str, float | None]:
        out: dict[str, float | None] = {"row10_recall@5": _mean4([row10_recall[q] for q in ids])}
        for k in CONTROL_KS[1:]:
            out[f"recall@{k}"] = _mean4([recall[k][q] for q in ids])
        return out

    sets = sorted({q.dataset for q in answerable})
    return {
        "questions": len(questions),
        "answerable": len(answerable),
        "router": router,
        "ceiling": {
            "answerable_complex": len(complex_ids & set(row10_recall)),
            "value": ceiling,
            "minimum": ROW12_CEILING_MIN,
            "stops": row12_ceiling_stops(ceiling),
        },
        "control": {
            "all": {"n": len(answerable), **means([q.id for q in answerable])},
            **{
                d: {
                    "n": sum(q.dataset == d for q in answerable),
                    **means([q.id for q in answerable if q.dataset == d]),
                }
                for d in sets
            },
            "recall@5_differs_from_row10": differs,
        },
    }


def search_top_stored(questions: Sequence[Any], k: int) -> dict[str, list[Any]]:
    """Vector search from the stored question vectors, in read-only transactions.

    Nothing is embedded: a question without a stored vector stops the check.
    """
    from sqlalchemy import text

    from eval.run import check_workspaces, plan_question_vectors
    from src.common.db import make_engine, make_session_factory
    from src.ingestion.cache import EmbeddingCache
    from src.ingestion.chunking import EMBEDDING_MODEL, TiktokenEncoder
    from src.retrieval.vector import as_retrieved, search

    sessions = make_session_factory(make_engine())
    datasets = list(dict.fromkeys(q.dataset for q in questions))
    problem = check_workspaces(sessions, datasets)
    if problem:
        raise ValueError(problem)
    plans = plan_question_vectors(list(questions), EmbeddingCache(sessions), TiktokenEncoder())
    if any(p.missing for p in plans):
        raise ValueError("a question vector is not stored; nothing is embedded by this check")
    found: dict[str, list[Any]] = {}
    for p in plans:
        with sessions() as session:
            session.execute(text("SET TRANSACTION READ ONLY"))
            for q, h in zip(p.questions, p.plan.hashes, strict=True):
                hits = search(
                    session,
                    workspace_id=p.workspace,
                    query_embedding=p.plan.found[h][0],
                    embedding_model=EMBEDDING_MODEL,
                    k=k,
                )
                found[q.id] = as_retrieved(hits)
            session.rollback()
    return found


def run_row12(args: argparse.Namespace) -> int:
    from eval.datasets import load_datasets

    result = row12_free_checks(
        load_datasets(DATASETS), _read_json(args.row10_file), search_top=search_top_stored
    )
    r = result["router"]
    print(f"row 12 free checks (no model, $0, reads only): {result['questions']} questions")
    print("router, all:", r["all"])
    for group in ("by_set", "by_type", "by_rule"):
        print(f"router, {group.replace('_', ' ')}:", r[group])
    c = result["ceiling"]
    print(
        f"ceiling: {c['value']:.4f} over {result['answerable']} answerable questions "
        f"({c['answerable_complex']} complex); stop line 0.030: "
        f"{'STOPS: row 12 ends' if c['stops'] else 'holds'}"
    )
    for name, m in result["control"].items():
        print(f"control, {name}:", m)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / ROW12_FREE_NAME, result)
    return 2 if c["stops"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.calibrate", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="draw the 50 and write the labelling page (reads only)")
    p.add_argument("--run-file", type=Path, default=ROW1_RUN_FILE)
    p.add_argument("--judge-cache", type=Path, default=JUDGE_CACHE_FILE)
    p.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR)

    m = sub.add_parser("import-marks", help="check downloaded marks and write the labels file")
    m.add_argument("marks", type=Path)
    m.add_argument("--demo", action="store_true", help="demo marks: write demo_labels.json")
    m.add_argument("--sample", type=Path, help="default: the sample (or demo sample) file")
    m.add_argument("--out", type=Path, help="default: eval/judge_labels_v0.json (demo: results)")

    r = sub.add_parser("report", help="compare the labels with the judge's verdicts")
    r.add_argument("--demo", action="store_true", help="report on the demo files")
    r.add_argument("--labels", type=Path)
    r.add_argument("--verdicts", type=Path)
    r.add_argument("--out", type=Path)

    d = sub.add_parser("demo", help="write the demo page from made-up answers (reads nothing)")
    d.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR)

    f = sub.add_parser("fix", help="the registered judge fix: dry-run, design, held-out, rejudge")
    f.add_argument("stage", choices=["dry-run", *FIX_STAGES])
    f.add_argument("--yes", action="store_true", help="confirm that a paid stage may spend")
    f.add_argument(
        "--accept-failed-calibration",
        action="store_true",
        help="rejudge only: run after a failed held-out test, once the decision is committed",
    )
    f.add_argument("--run-file", type=Path, default=ROW1_RUN_FILE)
    f.add_argument("--labels", type=Path, default=LABELS_FILE)
    f.add_argument("--verdicts", type=Path, default=CALIBRATION_DIR / VERDICTS_NAME)
    f.add_argument("--judge-cache", type=Path, default=JUDGE_CACHE_FILE)
    f.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR)

    h = sub.add_parser("hand-check", help="row 10's hand check: prepare, import-marks, score")
    h.add_argument("step", choices=["prepare", "import-marks", "score"])
    h.add_argument("marks", type=Path, nargs="?", help="import-marks: the downloaded marks file")
    h.add_argument("--row1-file", type=Path, default=ROW1_RUN_FILE)
    h.add_argument("--rejudged", type=Path, default=CALIBRATION_DIR / ROW1_REJUDGED_NAME)
    h.add_argument("--row10-file", type=Path, default=ROW10_FULL_FILE)
    h.add_argument("--judge-cache", type=Path, default=JUDGE_CACHE_FILE)
    h.add_argument("--labels", type=Path, default=HAND_LABELS_FILE)
    h.add_argument("--out-dir", type=Path, default=HAND_DIR)

    r11 = sub.add_parser("row11", help="row 11, part 1: the free stage and the calibration")
    r11.add_argument("step", choices=["free-stage", "calibrate"])
    r11.add_argument("--dry-run", action="store_true", help="count and price; send nothing")
    r11.add_argument("--yes", action="store_true", help="calibrate: confirm the paid calls")
    r11.add_argument("--model", default=CHECK_MODEL, help="calibrate: the checking model")
    r11.add_argument("--row1-file", type=Path, default=ROW1_RUN_FILE)
    r11.add_argument("--rejudged", type=Path, default=CALIBRATION_DIR / ROW1_REJUDGED_NAME)
    r11.add_argument("--row10-file", type=Path, default=ROW10_FULL_FILE)
    r11.add_argument("--labels", type=Path, default=LABELS_FILE)
    r11.add_argument("--judge-cache", type=Path, default=JUDGE_CACHE_FILE)
    r11.add_argument("--out-dir", type=Path, default=ROW11_DIR)
    r11.add_argument("--spend-file", type=Path, default=ROW11_SPEND_FILE)

    r12 = sub.add_parser("row12", help="row 12, part one: the router's free checks")
    r12.add_argument("step", choices=["free-checks"])
    r12.add_argument("--row10-file", type=Path, default=ROW10_FULL_FILE)
    r12.add_argument("--out-dir", type=Path, default=ROW12_DIR)
    return parser


def _is_real_labels_path(path: Path) -> bool:
    """True for the committed labels file, or any file with its name."""
    return path.name == LABELS_FILE.name or path.resolve() == LABELS_FILE.resolve()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            from eval.datasets import load_datasets

            questions = {
                q.id: (q.question, q.expected_answer or "") for q in load_datasets(DATASETS)
            }
            counts = prepare(
                _read_json(args.run_file),
                run_file_name=args.run_file.name,
                questions=questions,
                fetch_texts=fetch_chunk_texts,
                cache=JudgeCache(args.judge_cache),
                out_dir=args.out_dir,
            )
            print(
                f"{counts['judged']} judged answers; drew {counts['drawn']}; "
                f"{counts['passages']} passages read and matched to the judge cache."
            )
            print(f"Wrote {PAGE_NAME}, {SAMPLE_NAME} and {VERDICTS_NAME} to {args.out_dir}")
        elif args.command == "import-marks":
            if args.demo:
                sample_path = args.sample or CALIBRATION_DIR / DEMO_SAMPLE_NAME
                out = args.out or CALIBRATION_DIR / DEMO_LABELS_NAME
                if _is_real_labels_path(out):
                    print("Demo labels are never written to the real labels file.", file=sys.stderr)
                    return 1
            else:
                sample_path = args.sample or CALIBRATION_DIR / SAMPLE_NAME
                out = args.out or LABELS_FILE
            if out.exists():
                print(f"{out} already exists; it is not overwritten.", file=sys.stderr)
                return 1
            sample = _read_json(sample_path)["question_ids"]
            marks = parse_marks(_read_json(args.marks), sample, demo=args.demo)
            out.parent.mkdir(parents=True, exist_ok=True)
            _write_json(out, labels_document(marks))
            print(f"Wrote {len(marks)} labels to {out}")
        elif args.command == "report":
            if args.demo:
                labels = args.labels or CALIBRATION_DIR / DEMO_LABELS_NAME
                verdicts = args.verdicts or CALIBRATION_DIR / DEMO_VERDICTS_NAME
                out = args.out or CALIBRATION_DIR / DEMO_REPORT_NAME
            else:
                labels = args.labels or LABELS_FILE
                verdicts = args.verdicts or CALIBRATION_DIR / VERDICTS_NAME
                out = args.out or CALIBRATION_DIR / REPORT_NAME
            result = report(_read_json(labels), _read_json(verdicts), demo=args.demo)
            _print_measure("Correctness", result["correctness"])
            _print_measure("Faithfulness", result["faithfulness"])
            if args.demo:
                print("Demo: no pass or fail.")
            else:
                print("Calibration:", "PASS" if result["passed"] else "FAIL")
            out.parent.mkdir(parents=True, exist_ok=True)
            _write_json(out, result)
        elif args.command == "hand-check":
            return run_hand_check(args)
        elif args.command == "row11":
            return run_row11(args)
        elif args.command == "row12":
            return run_row12(args)
        elif args.command == "fix":
            return run_fix_stage(
                load_fix_context(args),
                args.stage,
                args.yes,
                None,
                accept_failed_calibration=args.accept_failed_calibration,
            )
        else:
            write_demo(args.out_dir)
            names = f"{DEMO_PAGE_NAME}, {DEMO_SAMPLE_NAME} and {DEMO_VERDICTS_NAME}"
            print(f"Wrote {names} to {args.out_dir}")
    except (ValueError, KeyError, OSError, JudgeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
  content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>{{TITLE}}</title>
<style>
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 980px; margin: 0 auto; padding: 16px;
         color: #1c1c1c; background: #fafafa; }
  h1 { font-size: 1.3em; margin: 0 0 8px; }
  h2 { font-size: 1.05em; margin: 18px 0 6px; }
  details { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 8px 14px; }
  summary { cursor: pointer; font-weight: 600; }
  .bar { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin: 14px 0;
         position: sticky; top: 0; background: #fafafa; padding: 8px 0; z-index: 1;
         border-bottom: 1px solid #ddd; }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; background: #fff; border: 1px solid #ddd;
          border-radius: 6px; padding: 10px 12px; }
  .passage { margin-bottom: 10px; font-size: 0.93em; }
  .passage b { display: block; margin-bottom: 4px; }
  .marks { display: grid; grid-template-columns: max-content auto; gap: 10px 14px;
           align-items: center; background: #fff; border: 1px solid #bbb; border-radius: 6px;
           padding: 12px; margin: 12px 0; }
  button { font: inherit; padding: 6px 14px; border: 1px solid #888; border-radius: 6px;
           background: #fff; cursor: pointer; }
  button[aria-pressed="true"] { background: #1c1c1c; color: #fff; border-color: #1c1c1c; }
  input { font: inherit; padding: 5px 8px; width: 14em; }
  .muted { color: #555; }
  .demo { background: #fde68a; border: 2px solid #b45309; border-radius: 6px; padding: 10px 14px;
          font-weight: 700; margin: 0 0 12px; }
</style>
</head>
<body>
{{BANNER}}<h1>{{TITLE}}</h1>
<details open>
<summary>How to mark</summary>
{{GUIDE}}
<p>Examples (made up, not from the answers below):</p>
<ul>
{{EXAMPLES}}
</ul>
<p class="muted">Your marks are kept in this browser as you go, so you can close the page and come
back. Open the same file in the same browser to resume. Use "Download marks" to save them as a
file.</p>
</details>

<div class="bar">
  <button id="back" type="button">Back</button>
  <button id="next" type="button">Next</button>
  <span id="progress"></span>
  <button id="download" type="button">Download marks</button>
</div>

<div class="marks">
  <span>Correct? (against the reference)</span>
  <span><button type="button" data-field="correct" data-value="yes">Yes</button>
        <button type="button" data-field="correct" data-value="no">No</button></span>
  <span>Every claim supported by the passages?</span>
  <span><button type="button" data-field="supported" data-value="yes">Yes</button>
        <button type="button" data-field="supported" data-value="no">No</button></span>
  <label for="reason">Reason (one word, optional)</label>
  <input id="reason" maxlength="24" autocomplete="off" spellcheck="false">
</div>

<h2>Question</h2>
<div class="text" id="question"></div>
<h2>Reference answer</h2>
<div class="text" id="reference"></div>
<h2>Model's answer</h2>
<div class="text" id="answer"></div>
<h2>The 5 passages the model was shown</h2>
<div id="passages"></div>

<script id="page-data" type="application/json">{{DATA}}</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("page-data").textContent);
const ITEMS = DATA.items;
const STORE = "judge-calibration-v0:" + DATA.key;
const saved = (() => {
  try { return JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (e) { return {}; }
})();
const marks = saved.marks || {};
let position = Math.min(Math.max(saved.position || 0, 0), ITEMS.length - 1);

function store() {
  try {
    localStorage.setItem(STORE, JSON.stringify({ marks: marks, position: position }));
  } catch (e) {
    alert("The browser would not save your marks. Use Download marks to keep them.");
  }
}

function markOf(id) {
  if (!marks[id]) { marks[id] = { correct: null, supported: null, reason: "" }; }
  return marks[id];
}

function done(id) {
  const m = marks[id];
  return !!m && typeof m.correct === "boolean" && typeof m.supported === "boolean";
}

function cleanReason(value) {
  return value.toLowerCase().replace(/[^a-z0-9-]/g, "").replace(/^-+/, "").slice(0, 24);
}

function setText(id, text) { document.getElementById(id).textContent = text; }

function show() {
  const item = ITEMS[position];
  const m = markOf(item.id);
  setText("question", item.question);
  setText("reference", item.reference);
  setText("answer", item.answer);
  const box = document.getElementById("passages");
  box.replaceChildren();
  item.passages.forEach((text, i) => {
    const div = document.createElement("div");
    div.className = "text passage";
    const label = document.createElement("b");
    label.textContent = "Passage " + (i + 1);
    div.appendChild(label);
    div.appendChild(document.createTextNode(text));
    box.appendChild(div);
  });
  document.querySelectorAll("button[data-field]").forEach((b) => {
    const value = m[b.dataset.field];
    const pressed = value !== null && (value ? "yes" : "no") === b.dataset.value;
    b.setAttribute("aria-pressed", pressed ? "true" : "false");
  });
  document.getElementById("reason").value = m.reason;
  const finished = ITEMS.filter((x) => done(x.id)).length;
  setText("progress", "Answer " + (position + 1) + " of " + ITEMS.length + ". Fully marked: "
    + finished + " of " + ITEMS.length + ".");
  document.getElementById("back").disabled = position === 0;
  document.getElementById("next").disabled = position === ITEMS.length - 1;
  window.scrollTo(0, 0);
}

document.querySelectorAll("button[data-field]").forEach((b) => {
  b.addEventListener("click", () => {
    markOf(ITEMS[position].id)[b.dataset.field] = b.dataset.value === "yes";
    store();
    show();
  });
});

document.getElementById("reason").addEventListener("input", (event) => {
  const value = cleanReason(event.target.value);
  event.target.value = value;
  markOf(ITEMS[position].id).reason = value;
  store();
});

document.getElementById("back").addEventListener("click", () => {
  if (position > 0) { position -= 1; store(); show(); }
});
document.getElementById("next").addEventListener("click", () => {
  if (position < ITEMS.length - 1) { position += 1; store(); show(); }
});

document.getElementById("download").addEventListener("click", () => {
  const out = ITEMS.filter((x) => done(x.id)).map((x) => ({
    id: x.id, correct: marks[x.id].correct, supported: marks[x.id].supported,
    reason: marks[x.id].reason || "",
  }));
  if (out.length < ITEMS.length && !confirm("Only " + out.length + " of " + ITEMS.length
      + " answers are fully marked. Download anyway?")) { return; }
  const blob = new Blob([JSON.stringify({ format: DATA.marksFormat, marks: out }, null, 2)],
    { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "judge_marks_v0.json";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

show();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
