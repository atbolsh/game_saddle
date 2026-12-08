"""The formal test suite: numbered stages, one command each, PASS/FAIL lines.

Run on the REMOTE box (GPU + NAMS), in order, as soon as setup_env.sh has
finished::

    python -m training.selftest t0     # seconds   env + imports + NAMS pref round-trip
    python -m training.selftest t1     # seconds   pure-python units
    python -m training.selftest t2     # seconds   materialized data + manifest
    python -m training.selftest t3     # minutes   4-bit load, forward/backward
    python -m training.selftest t4     # ~15-30m   batch parity + smoke train + rollback
    python -m training.selftest t5     # ~10-20m   datagen 2 games, --parallel 2
    python -m training.selftest t6     # minutes   batched-vs-solo generation A/B
    python -m training.selftest t7     # minutes   t5 traces -> real train steps
    python -m training.selftest t8     # ~15-40m   real serial datagen timing
    python -m training.selftest t9     # ~10-25m   same workload at --parallel 3
    python -m training.selftest t10    # ~20-30m   timed train batches + epoch est.
    python -m training.selftest t11    # ~25-45m   weekend-shaped p8 datagen est.

or everything in order with ``python -m training.selftest all``. Every stage
prints exactly one line ``TEST <id> PASS/FAIL: <evidence>`` (paste those
lines back for review); failures also print the traceback to stderr. Later
stages assume earlier ones passed (t7 consumes t5's output). No pytest, no
new dependencies -- plain asserts.

Stage map (rationale in the Intermission plan):

  * t0-env      imports + versions + CUDA + bitsandbytes; NAMS
                add_preference text round-trip (byte identity)
  * t1-pure     parse_rating, parse_target (TARGET: gold|openings, i /
                none), ExtractorType.NONE, the shape/scale reward split
                (rating_advantage / example_scale / moves_from_eat /
                build_span_weights),
                oracle_verdict (incl. count_off + counted-turn tolerance) +
                _oracle_meta geometry, image noise,
                tripwire, _rewrite_image_urls, Game/PlayerAnchor/Analyst
                sources on fabricated dirs (example_weight, oracle
                modifiers, novelty toggle), epoch_batches bucketing,
                stack_equal_length, partition_prefill_batches
                (T>=8700 longs cap at 3; shorts stay one batch),
                run_weekend --checkpoint (rejects
                --start-checkpoint / --resume-checkpoint), datagen
                --multi-gold vs smoke sealed, boundary
                openings / multi-gold / END_GAME parse (base class too);
                universal openings on settings_to_dict; openings JSON
                backfill; leak scrubber covers openings; END_GAME oracle
                correct/wrong + action-balance 1.0; unified prompt composition;
                core-tip numbered categories + labeled dump shape;
                batch-cap-aware step estimate; cosine floor clamp;
                NAMS similarity retrieval off (prompt + scratchpad only);
                openings reconcile (hand-edited gaps -> walls, strip
                openings before settings_from_dict)
  * t2-data     manifest loads, per-source counts vs meta.json, probes exist
  * t3-model    4-bit QLoRA load, terminator, CE/KD forward+backward
                (image example included), teacher-path sanity, kd_anchor
                base-fallback parity, example_weight exact-scaling
                regression, bounded-unlikelihood loss finite/non-negative,
                kd rejects negative weights
  * t4-train    batch-4 vs batch-1 loss parity, CLI smoke train (CE + KD +
                negative span + image), forced-rollback variant (hard tier)
  * t5-datagen  2 games x 5 moves at --parallel 2: traces, images, stats,
                plots, tripwire silent (sealed one-gold default; does
                NOT pass --multi-gold)
  * t6-ab       generate_batch vs generate equivalence, greedy
  * t7-e2e      Game + PlayerAnchor + Analyst sources over t5's output
                through real train steps
  * t8-timing   REAL serial datagen run (startup excluded), s/generation
                + serial epoch extrapolation; t9's baseline
  * t9-parallel t8's exact workload at --parallel 3, compared on
                seconds_per_generation (speedup reported, slowdown asserted)
  * t10-traintime  4 timed micro-batches from every loss category on the
                real overnight corpus (T10_DATAGEN_LABEL to change), peak
                VRAM per category (tripwire vs the 2026-07-31 OOM), and a
                whole-epoch train-time estimate; saves NO checkpoint
  * t11-weekend  12 games × 4 moves at --parallel 12; warmup vs steady
                3000-gen estimate (the weekend-shaped number; t8 is serial)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent


# ================================================================ fixtures

def _tiny_png(path: Path, seed: int = 0, size: int = 96) -> Path:
    """A small deterministic board-like image (colored cells on a grid)."""
    import random

    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    cell = size // 6
    for gx in range(6):
        for gy in range(6):
            if rng.random() < 0.25:
                color = rng.choice(
                    [(200, 40, 40), (40, 160, 40), (220, 180, 30), (60, 60, 200)]
                )
                draw.rectangle(
                    [gx * cell, gy * cell, (gx + 1) * cell - 1,
                     (gy + 1) * cell - 1],
                    fill=color,
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _text_example(text_in: str, text_out: str, **extra) -> dict:
    return {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": text_in}]},
        ],
        "target_text": text_out,
        **extra,
    }


def _image_example(img_path: Path, text_in: str, text_out: str,
                   **extra) -> dict:
    return {
        "messages": [
            {"role": "user", "content": [
                {"type": "image", "url": str(img_path)},
                {"type": "text", "text": text_in},
            ]},
        ],
        "target_text": text_out,
        **extra,
    }


def _write_smoke_jsonl(dir_: Path) -> Path:
    """The t4 smoke set: CE text, CE image, KD, negative-span -- two of each
    so micro-batching has something to bucket."""
    img_a = _tiny_png(dir_ / "img_a.png", seed=1)
    img_b = _tiny_png(dir_ / "img_b.png", seed=2)
    rows = [
        _text_example("What is 2 + 3? Reply with the number.", "5"),
        _text_example("Name the color of a clear daytime sky.",
                      "The sky is blue."),
        _image_example(img_a, "Describe this board in one short sentence.",
                       "A small grid with a few colored cells."),
        _image_example(img_b, "Is anything drawn on this board?",
                       "Yes, several colored cells on a light grid."),
        _text_example("Say the word 'hello'.", "hello", loss="kd"),
        _text_example("Count from 1 to 3.", "1, 2, 3", loss="kd"),
        _text_example(
            "Where is the gold?",
            "The gold is at 3 o'clock. WRONG: it is at 9 o'clock.",
            span_weights=[[0, 27, 0.5], [28, 58, -1.0]],
        ),
        _text_example(
            "Which way is the wall?",
            "The wall is ahead. Actually behind.",
            span_weights=[[0, 18, 0.6], [19, 35, -0.5]],
        ),
    ]
    path = dir_ / "smoke.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _run_cli(argv: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    """Run a repo CLI as a subprocess, capturing output for the evidence."""
    return subprocess.run(
        [sys.executable, "-m", *argv],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout,
    )


def _newest(pattern: str, base: Path = REPO_ROOT) -> Path:
    matches = sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not matches:
        raise AssertionError(f"nothing matches {base / pattern}")
    return matches[-1]


def _free_cuda(*objs) -> None:
    import gc

    import torch

    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


# ================================================================== stages

def t0_env() -> str:
    """Imports, versions, CUDA, plus a NAMS ``add_preference`` byte-fidelity
    probe (the remote box has Neo4j; this stage is already CUDA-gated)."""
    import asyncio
    import platform

    import torch
    import transformers
    from packaging.version import Version

    assert Version(transformers.__version__) >= Version("5.10"), (
        f"transformers {transformers.__version__} < 5.10 (the registry "
        "models need it)"
    )
    assert torch.cuda.is_available(), "CUDA not visible from torch"
    import bitsandbytes  # noqa: F401  (import is the test)
    import peft
    import matplotlib
    from PIL import Image  # noqa: F401

    from agent import memory as mem

    async def _nams_pref_roundtrip() -> None:
        client = await mem.connect()
        try:
            await mem.assert_preference_text_roundtrip(client)
        finally:
            await client.close()

    asyncio.run(_nams_pref_roundtrip())

    gpu = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    return (
        f"python {platform.python_version()}, torch {torch.__version__}, "
        f"transformers {transformers.__version__}, peft {peft.__version__}, "
        f"bitsandbytes {bitsandbytes.__version__}, "
        f"matplotlib {matplotlib.__version__}; {gpu} ({vram:.0f} GiB); "
        "NAMS add_preference round-trip ok"
    )


def t1_pure() -> str:
    """The pure-python units -- no GPU, no NAMS, no downloads."""
    import io
    import math
    import random
    from collections import Counter

    from PIL import Image

    from agent.memory import (
        ANALYST_TAG,
        is_analyst_text,
        make_memory_settings,
        strip_analyst_lines,
        tag_analyst_text,
    )
    from agent.modes import parse_rating, parse_target, parse_tip_line, parse_wrong_spans
    from training.game_traces import (
        ACTION_BALANCE_CAP,
        ADV_CAP,
        ORACLE_MATCH_SPAN,
        ORACLE_WRONG_SCALE,
        ORACLE_WRONG_SPAN,
        TRANSITION_BOOST,
        WRONG_SPAN_WEIGHT,
        ANALYST_BATCH_CAP,
        AnalystTraceSource,
        GameTraceSource,
        NoveltyTracker,
        PlayerAnchorSource,
        action_balance_multipliers,
        build_span_weights,
        example_scale,
        moves_from_eat,
        oracle_verdict,
        rating_advantage,
    )
    from training.generate_game_traces import (
        PERCEPTION_QUESTION_GROUPS,
        _assert_no_analyst_leak,
        _game_time_from_end,
        _move_duration,
        _multi_gold_stop,
        _oracle_meta,
        _rewrite_image_urls,
        _sample_perception_question,
        _sealed_empty,
        _settings_after_action,
        _settings_from_messages,
        _stamp_outcome_in_jsonl,
        _unfinished_from_traces,
        build_parser as traces_parser,
    )
    from training.image_noise import make_image_filter, noise_image
    from training.planted_errors import (
        scramble_clock,
        scramble_directions,
        scramble_move_token,
        scramble_player_reply,
    )
    from training.train import (
        DataSource,
        MetricGuard,
        TrainingExample,
        _clamp_cosine_scheduler,
        epoch_batches,
        estimate_steps_per_epoch,
        pack_prefix_windows,
    )

    checks = 0

    # ---- NAMS extraction is off (ExtractorType.NONE); junk NER must not
    # mint Entity nodes from OBS/LaTeX. spaCy/GLiNER weights still install.
    ext = make_memory_settings().extraction
    kind = getattr(ext.extractor_type, "value", ext.extractor_type)
    assert str(kind).lower() == "none", ext.extractor_type
    assert ext.enable_llm_fallback is False
    checks += 1

    # ---- parse_rating: plain, bold variants, last-wins, clamp, absent,
    # leading [ANALYST] (the model sometimes emits the persistence tag)
    for text, expected in [
        ("...verdict.\nRATING: 0.5", 0.5),
        ("**RATING:** -0.25", -0.25),
        ("**RATING**: 1", 1.0),
        ("RATING: 0.1\nrethinking...\nRATING: -0.9", -0.9),
        ("RATING: 7", 1.0),          # clamped
        ("no verdict here", None),
        ("[ANALYST] RATING: 0.5", 0.5),
        ("[ANALYST] **RATING:** -0.25", -0.25),
        ("RATING: 0.1\n[ANALYST] RATING: -0.9", -0.9),
        ("[ANALYST] no verdict here", None),
    ]:
        got = parse_rating(text)
        assert got == expected, f"parse_rating({text!r}) = {got}, want {expected}"
        checks += 1

    # ---- parse_target: gold/openings + 0-based index, none, last-wins,
    # [ANALYST] prefix, optional brackets; bad kind / missing -> None
    for text, expected in [
        ("TARGET: gold, 0", {"kind": "gold", "index": 0}),
        ("TARGET: openings, 1", {"kind": "openings", "index": 1}),
        ("TARGET: opening, 2", {"kind": "openings", "index": 2}),
        ("TARGET: gold, [0]", {"kind": "gold", "index": 0}),
        ("TARGET: none", {"kind": "none", "index": None}),
        ("**TARGET:** gold, 0", {"kind": "gold", "index": 0}),
        ("TARGET: gold, 0\nTARGET: openings, 1",
         {"kind": "openings", "index": 1}),
        ("[ANALYST] TARGET: gold, 0", {"kind": "gold", "index": 0}),
        # reply opening with an "Analyst:" self-label, TARGET on the
        # same line (no newline between) -- not a parse failure
        ("Analyst: TARGET: gold, 0", {"kind": "gold", "index": 0}),
        ("**Analyst:** TARGET: none\nprose after",
         {"kind": "none", "index": None}),
        ("TARGET: golds, 0", None),          # not a JSON key
        ("TARGET: left, 0", None),
        ("TARGET: gold", None),              # no index
        ("we set TARGET: gold, 0 earlier", None),  # mid-prose, not a line
        ("no target here", None),
    ]:
        got = parse_target(text)
        assert got == expected, f"parse_target({text!r}) = {got}, want {expected}"
        checks += 1

    # ---- parse_wrong_spans: quoted span, unverified kept, [ANALYST] prefix
    src = "The gold is at 3 o'clock. [FORWARD]"
    got = parse_wrong_spans('WRONG: "3 o\'clock"', src)
    assert got == {"verified": ["3 o'clock"], "unverified": []}, got
    got = parse_wrong_spans('[ANALYST] WRONG: "3 o\'clock"', src)
    assert got == {"verified": ["3 o'clock"], "unverified": []}, got
    got = parse_wrong_spans('[ANALYST] WRONG: "never said this"', src)
    assert got == {"verified": [], "unverified": ["never said this"]}, got
    got = parse_wrong_spans("no spans here", src)
    assert got == {"verified": [], "unverified": []}, got
    checks += 1

    # ---- parse_tip_line: last-wins, [ANALYST] prefix
    assert parse_tip_line("TIP: rotate toward the gold") == "rotate toward the gold"
    assert parse_tip_line("[ANALYST] TIP: rotate toward the gold") == (
        "rotate toward the gold"
    )
    assert parse_tip_line("TIP: draft\n[ANALYST] TIP: final wording") == (
        "final wording"
    )
    assert parse_tip_line("[ANALYST] no tip here") is None
    checks += 1

    # ---- rating_advantage / example_scale: the reply-wide SCALE half of
    # the 2026-08-05 shape/scale split (module docstring + postmortem in
    # training/game_traces.py). Exp-advantage vs the corpus mean, hard
    # floor at -0.5, cap at ADV_CAP, ADDITIVE win boost 1.0 * 0.95^d
    # and eat boost 0.5 * 0.95^d (same gamma; no credit after the eat).
    assert abs(rating_advantage(0.6, baseline=0.6) - 1.0) < 1e-9
    assert abs(rating_advantage(0.8, baseline=0.6)
               - math.exp(0.2 / 0.3)) < 1e-9      # ~2x per +0.2 of rating
    assert rating_advantage(-0.5, baseline=0.6) == 0.0   # floor: exactly 0
    assert rating_advantage(-1.0, baseline=0.6) == 0.0   # NEVER negative
    assert rating_advantage(1.0, baseline=-0.4) == ADV_CAP  # capped at 3.0
    # win boost is additive on the scale: rescues even a floored reply
    assert abs(example_scale(0.6, 0.6, game_won=True, moves_from_end=0)
               - 2.0) < 1e-9                      # 1.0 base + 1.0 boost
    assert abs(example_scale(-1.0, 0.6, game_won=True, moves_from_end=8)
               - 0.95 ** 8) < 1e-9                # floored base, boost only
    assert example_scale(-0.5, 0.6, game_won=False,
                         moves_from_end=None) == 0.0     # floor, no rescue
    # eat boost: half the win scale, same gamma, spike at the event
    assert abs(example_scale(0.6, 0.6, game_won=False, moves_from_end=None,
                             moves_from_eat=0)
               - 1.5) < 1e-9                      # 1.0 base + 0.5 eat
    assert abs(example_scale(-1.0, 0.6, game_won=False, moves_from_end=None,
                             moves_from_eat=8)
               - 0.5 * 0.95 ** 8) < 1e-9          # floored, eat-rescue
    assert abs(example_scale(0.6, 0.6, game_won=True, moves_from_end=0,
                             moves_from_eat=0)
               - 2.5) < 1e-9                      # win + eat stack (exit after eat)
    eats = [2, 5]
    assert moves_from_eat(0, eats) == 2
    assert moves_from_eat(2, eats) == 0
    assert moves_from_eat(3, eats) == 2           # next eat, not the previous
    assert moves_from_eat(5, eats) == 0
    assert moves_from_eat(6, eats) is None        # after last eat: no credit
    # duration-aware: [CLOCK 10] then eat -> 10 game-time steps
    dur = {0: 10, 1: 1}
    assert moves_from_eat(0, [1], dur) == 10
    assert moves_from_eat(1, [1], dur) == 0
    assert moves_from_eat(0, [1], None) == 1      # all-1s / old corpora
    # duration 0 (perception) immediately before an eat shares the eat
    assert moves_from_eat(0, [1], {0: 0, 1: 1}) == 0
    assert _game_time_from_end([1, 10, 0, 1]) == [11, 10, 0, 0]
    assert _game_time_from_end([1, 1, 1, 1]) == [3, 2, 1, 0]
    assert _game_time_from_end([]) == []
    assert _move_duration("CLOCK", 12) == 12
    assert _move_duration("CLOCK", None) == 1
    assert _move_duration("FORWARD", None) == 1
    assert _move_duration("END_GAME", 1) == 1
    assert _move_duration(None, None) == 0
    checks += 29

    # ---- build_span_weights: the within-reply SHAPE half -- base 1.0,
    # verified WRONG spans at WRONG_SPAN_WEIGHT (-0.5 = bounded
    # unlikelihood, train.py NEGATIVE WEIGHTS), the oracle's move-token
    # modifier LAST (ground truth outranks the analyst on overlap).
    tgt = "go left WRONG: gold is right [CLOCK]"
    spans = build_span_weights(tgt, wrong_spans=["WRONG: gold is right"])
    assert spans[0] == (0, len(tgt), 1.0), spans[0]
    assert spans[1][2] == WRONG_SPAN_WEIGHT and \
        tgt[spans[1][0]:spans[1][1]].startswith("WRONG"), spans[1]
    ok = build_span_weights(tgt, wrong_spans=[], action="CLOCK",
                            verdict="correct")
    assert ok[-1] == (tgt.rfind("[CLOCK]"), len(tgt), ORACLE_MATCH_SPAN), ok
    bad = build_span_weights(tgt, wrong_spans=[], action="CLOCK",
                             verdict="wrong")
    assert bad[-1][2] == ORACLE_WRONG_SPAN, bad
    # neutral / unknown verdicts add NO modifier; missing token is skipped
    assert len(build_span_weights(tgt, wrong_spans=[], action="CLOCK",
                                  verdict="neutral")) == 1
    assert len(build_span_weights(tgt, wrong_spans=[], action="FORWARD",
                                  verdict="correct")) == 1
    # counted token: last \[ACTION(?: count)?\] match; count_off splits
    counted = "reason [CLOCK 25]"
    off = build_span_weights(counted, wrong_spans=[], action="CLOCK",
                             verdict="count_off")
    tok_start = counted.rfind("[CLOCK 25]")
    assert (tok_start, tok_start + len("[CLOCK 25]"),
            ORACLE_MATCH_SPAN) in off, off
    dig_start = counted.rfind("25")
    assert (dig_start, dig_start + 2, ORACLE_WRONG_SPAN) in off, off
    whole_ok = build_span_weights(counted, wrong_spans=[], action="CLOCK",
                                  verdict="correct")
    assert whole_ok[-1] == (tok_start, tok_start + len("[CLOCK 25]"),
                            ORACLE_MATCH_SPAN), whole_ok
    whole_bad = build_span_weights(counted, wrong_spans=[], action="CLOCK",
                                   verdict="wrong")
    assert whole_bad[-1][2] == ORACLE_WRONG_SPAN, whole_bad
    bare_off = build_span_weights("reason [CLOCK]", wrong_spans=[],
                                  action="CLOCK", verdict="count_off")
    assert len(bare_off) == 1 and bare_off[0][2] == 1.0, bare_off
    checks += 11

    # ---- oracle_verdict geometry (crutch block in game_traces.py):
    # compass convention, positive rel_bearing = gold clockwise of facing
    STEP = math.pi / 30
    for args, want in [
        (("FORWARD", "FORWARD", 0.0, True), "correct"),   # exact match
        (("CLOCK", "CLOCK", 4 * STEP, False), "correct"),  # n=1, steps=4
        (("ANTICLOCK", "CLOCK", 3.05, False), "count_off"),  # ~behind, n=1
        (("FORWARD", "CLOCK", 0.25, False), "neutral"),   # inside 20deg cone
        # missed forward: ANY turn under a ray hit is wrong since the
        # 2026-08-11 tightening (was the "fine-tuning" neutral)
        (("CLOCK", "FORWARD", 0.3, True), "wrong"),
        (("ANTICLOCK", "FORWARD", 0.3, True), "wrong"),   # other direction
        (("FORWARD", "CLOCK", 0.5, False), "wrong"),      # 28.6deg: outside 20deg cone (was neutral at 45deg)
        (("FORWARD", "CLOCK", 1.2, False), "wrong"),      # well outside the cone
        (("CLOCK", "ANTICLOCK", -0.8, False), "wrong"),   # away from gold
        ((None, "FORWARD", 0.0, True), "unknown"),        # perception round
        (("CLOCK", None, None, None), "unknown"),         # pre-oracle corpus
        (("END_GAME", "FORWARD", 0.0, True), "wrong"),    # quit while gold remains
        (("END_GAME", "END_GAME", None, False), "correct"),  # sealed empty
        (("FORWARD", "END_GAME", None, False), "wrong"),  # should have quit
        ((None, "END_GAME", None, False), "unknown"),     # perception on empty
        # counted turns: in-tolerance / out / floor 3 / 10% / either-turn
        (("CLOCK", "CLOCK", 0.7, False), "count_off"),    # ~7 steps, n=1
        (("CLOCK", "CLOCK", 0.7, False, 7), "correct"),
        (("CLOCK", "CLOCK", 0.7, False, 25), "count_off"),
        (("CLOCK", "CLOCK", 5 * STEP, False), "count_off"),  # n=1, steps=5
        (("CLOCK", "CLOCK", 10 * STEP, False, 7), "correct"),
        (("CLOCK", "CLOCK", 10 * STEP, False, 13), "correct"),
        (("CLOCK", "CLOCK", 10 * STEP, False, 6), "count_off"),
        (("CLOCK", "CLOCK", 10 * STEP, False, 14), "count_off"),
        (("CLOCK", "CLOCK", 50 * STEP, False, 45), "correct"),
        (("CLOCK", "CLOCK", 50 * STEP, False, 55), "correct"),
        (("CLOCK", "CLOCK", 50 * STEP, False, 44), "count_off"),
        (("CLOCK", "ANTICLOCK", -0.8, False, 52), "wrong"),  # long way
        (("ANTICLOCK", "CLOCK", 3.05, False, 31), "correct"),
        (("ANTICLOCK", "CLOCK", 3.05, False, 30), "correct"),
        (("CLOCK", "CLOCK", 0.47, False, 5), "correct"),  # prompt worked example
        (("CLOCK", "CLOCK", 0.47, False, 25), "count_off"),
    ]:
        got = oracle_verdict(*args)
        assert got == want, f"oracle_verdict{args} = {got}, want {want}"
        checks += 1

    # ---- _oracle_meta: TARGET line is engine-validated; invalid/missing
    # falls back to nearest gold, else nearest opening, else END_GAME.
    # Agent center-board facing 12 o'clock (theta=0, facing (sin,cos)).
    # Boards below are never equidistant on the fallback path.
    base_settings = {"agent_x": 0.5, "agent_y": 0.5, "direction": 0.0,
                     "agent_r": 0.05, "gold_r": 0.03}
    g0 = {"kind": "gold", "index": 0}
    north = _oracle_meta({**base_settings, "gold": [[0.5, 0.8]]}, g0)
    assert north["oracle_move"] == "FORWARD" and north["oracle_ray_hit"], north
    assert north["oracle_target_ok"] is True, north
    assert abs(north["oracle_rel_bearing"]) < 1e-9, north
    east = _oracle_meta({**base_settings, "gold": [[0.8, 0.5]]}, g0)
    assert east["oracle_move"] == "CLOCK" and not east["oracle_ray_hit"], east
    # the stamped bearing is round(rel, 4), so compare against the SAME
    # rounding -- pi/2 differs from 1.5708 by ~3.7e-6, far over any "exact"
    # tolerance (this assert failed at 1e-9 before the 2026-08-05 sweep)
    assert east["oracle_rel_bearing"] == round(math.pi / 2, 4), east
    west = _oracle_meta({**base_settings, "gold": [[0.2, 0.5]]}, g0)
    assert west["oracle_move"] == "ANTICLOCK", west
    # two golds, unequal distance: index 0 west (nearer, 0.3), index 1
    # east (farther, 0.4). Valid pick of the farther gold is honored.
    far_split = {**base_settings, "gold": [[0.2, 0.5], [0.9, 0.5]]}
    far_gold = _oracle_meta(far_split, {"kind": "gold", "index": 1})
    assert far_gold["oracle_move"] == "CLOCK", far_gold
    assert far_gold["oracle_target_ok"] is True and far_gold["oracle_index"] == 1
    near_gold = _oracle_meta(far_split, g0)
    assert near_gold["oracle_move"] == "ANTICLOCK", near_gold
    assert near_gold["oracle_target_ok"] is True and near_gold["oracle_index"] == 0
    # missing / OOB -> nearest-gold fallback, status "corrupt" (dropped
    # train-side; never a silent unknown)
    miss = _oracle_meta(far_split, None)
    assert miss["oracle_kind"] == "gold" and miss["oracle_index"] == 0, miss
    assert miss["oracle_move"] == "ANTICLOCK" and miss["oracle_target_ok"] is False
    assert miss["oracle_target_status"] == "corrupt", miss
    oob = _oracle_meta(far_split, {"kind": "gold", "index": 9})
    assert oob["oracle_index"] == 0 and oob["oracle_target_ok"] is False, oob
    assert oob["oracle_target_status"] == "corrupt", oob
    # openings while gold remains: a REAL object, wrong objective -- a
    # player mistake ("mismatch", trains) -> oracle aims at nearest gold
    gold_and_exit = {
        **far_split,
        "openings": [{"side": "top", "center": [0.5, 1.0], "width": 0.3}],
    }
    launder = _oracle_meta(gold_and_exit, {"kind": "openings", "index": 0})
    assert launder["oracle_kind"] == "gold" and launder["oracle_index"] == 0
    assert launder["oracle_target_ok"] is False
    assert launder["oracle_target_status"] == "mismatch", launder
    assert launder["oracle_move"] == "ANTICLOCK", launder
    # ...but an OOB opening index while gold remains is corrupt, not a
    # mismatch (the named object does not exist)
    launder_oob = _oracle_meta(gold_and_exit, {"kind": "openings", "index": 5})
    assert launder_oob["oracle_target_status"] == "corrupt", launder_oob
    # none while gold remains -> mismatch fallback, never END_GAME
    none_gold = _oracle_meta(far_split, {"kind": "none", "index": None})
    assert none_gold["oracle_move"] != "END_GAME", none_gold
    assert none_gold["oracle_kind"] == "gold" and none_gold["oracle_target_ok"] is False
    assert none_gold["oracle_target_status"] == "mismatch", none_gold
    # empty room, two openings unequal distance: top nearer (0.4) than
    # right (0.5). Valid non-nearest pick is honored.
    two_ops = {
        **base_settings, "gold": [],
        "openings": [
            {"side": "top", "center": [0.5, 0.9], "width": 0.3},
            {"side": "right", "center": [1.0, 0.5], "width": 0.2},
        ],
    }
    far_op = _oracle_meta(two_ops, {"kind": "openings", "index": 1})
    assert far_op["oracle_move"] == "CLOCK" and far_op["oracle_target_ok"], far_op
    near_op = _oracle_meta(two_ops, {"kind": "openings", "index": 0})
    assert near_op["oracle_move"] == "FORWARD" and near_op["oracle_target_ok"]
    assert near_op["oracle_ray_hit"], near_op
    # none while an opening exists -> mismatch, nearest-opening fallback
    none_op = _oracle_meta(two_ops, {"kind": "none", "index": None})
    assert none_op["oracle_kind"] == "openings" and none_op["oracle_index"] == 0
    assert none_op["oracle_target_ok"] is False
    assert none_op["oracle_target_status"] == "mismatch", none_op
    assert none_op["oracle_move"] == "FORWARD", none_op
    # sealed empty: none -> END_GAME ok; missing -> END_GAME corrupt
    none_t = {"kind": "none", "index": None}
    sealed_empty = _oracle_meta({**base_settings, "gold": []}, none_t)
    assert sealed_empty["oracle_move"] == "END_GAME", sealed_empty
    assert sealed_empty["oracle_rel_bearing"] is None, sealed_empty
    assert sealed_empty["oracle_target_ok"] is True, sealed_empty
    assert sealed_empty["oracle_target_status"] == "ok", sealed_empty
    sealed_miss = _oracle_meta({**base_settings, "gold": []}, None)
    assert sealed_miss["oracle_move"] == "END_GAME", sealed_miss
    assert sealed_miss["oracle_target_ok"] is False, sealed_miss
    assert sealed_miss["oracle_target_status"] == "corrupt", sealed_miss
    # valid gold pick while an opening also exists still aims at gold
    gold_over_exit = _oracle_meta(
        {**base_settings, "gold": [[0.8, 0.5]],
         "openings": [{"side": "top", "center": [0.5, 1.0], "width": 0.3}]},
        g0,
    )
    assert gold_over_exit["oracle_move"] == "CLOCK", gold_over_exit
    assert gold_over_exit["oracle_target_ok"] is True, gold_over_exit
    assert gold_over_exit["oracle_target_status"] == "ok", gold_over_exit
    checks += 17

    # ---- action balance (TEMPORARY HACK -- the screaming block above
    # action_balance_multipliers in training/game_traces.py): inverse
    # frequency mean/count, mass-preserving, capped at 4x either way.
    assert action_balance_multipliers({}) == {}
    eq = action_balance_multipliers({"A": 7, "B": 7, "C": 7})
    assert all(abs(m - 1.0) < 1e-9 for m in eq.values()), eq
    # the 2026-08-04 retest's real iter2 mix
    bal = action_balance_multipliers(
        {"ANTICLOCK": 1194, "CLOCK": 806, "FORWARD": 471}
    )
    mean = (1194 + 806 + 471) / 3
    assert abs(bal["ANTICLOCK"] - mean / 1194) < 1e-9, bal
    assert abs(bal["FORWARD"] - mean / 471) < 1e-9, bal
    assert bal["ANTICLOCK"] < 1.0 < bal["FORWARD"], bal
    # mass preservation: sum(count * mult) == total count (no cap engaged)
    assert abs(sum(n * bal[a] for a, n in
                   {"ANTICLOCK": 1194, "CLOCK": 806, "FORWARD": 471}.items())
               - 2471) < 1e-6, bal
    # degenerate mixes -> cap engages (both directions)
    capped = action_balance_multipliers({"A": 1000, "B": 5})
    assert capped["B"] == ACTION_BALANCE_CAP, capped     # not ~100x
    assert abs(capped["A"] - 502.5 / 1000) < 1e-9, capped  # under mean: no cap
    lo = action_balance_multipliers({"A": 100, "B": 1, "C": 1, "D": 1, "E": 1})
    assert lo["A"] == 1.0 / ACTION_BALANCE_CAP, lo       # dominant: floored
    assert lo["B"] == ACTION_BALANCE_CAP, lo
    # stray END_GAME is pinned at 1.0 and does not enter the mean
    mixed = action_balance_multipliers(
        {"ANTICLOCK": 10, "CLOCK": 10, "FORWARD": 10, "END_GAME": 1}
    )
    assert mixed["END_GAME"] == 1.0, mixed
    assert all(abs(mixed[a] - 1.0) < 1e-9 for a in ("ANTICLOCK", "CLOCK", "FORWARD")), mixed
    checks += 7

    # ---- NoveltyTracker (WORK IN PROGRESS -- "boredom" decay, block above
    # the class in training/game_traces.py): 0.9^k on consecutive identical
    # moves, floor 0.1, reset on a different move, perception (action None)
    # skipped WITHOUT resetting, independent per (session, game) key.
    nt = NoveltyTracker()
    seq = [nt.multiplier("s", 0, "ANTICLOCK") for _ in range(3)]
    assert all(abs(m - e) < 1e-9 for m, e in zip(seq, [1.0, 0.9, 0.81])), seq
    assert nt.multiplier("s", 0, None) == 1.0            # perception: skip...
    assert abs(nt.multiplier("s", 0, "ANTICLOCK") - 0.9 ** 3) < 1e-9, (
        "perception round RESET the streak (must skip, not reset)"
    )
    assert nt.multiplier("s", 0, "FORWARD") == 1.0       # different move
    assert abs(nt.multiplier("s", 0, "ANTICLOCK") - 1.0) < 1e-9  # streak reset
    assert nt.multiplier("s", 1, "ANTICLOCK") == 1.0     # other game: fresh
    for _ in range(40):
        floor = nt.multiplier("s2", 0, "CLOCK")
    assert abs(floor - 0.1) < 1e-9, f"floor not enforced: {floor}"
    checks += 6

    # ---- MetricGuard relative=False (ceiling-only drift meters -- the
    # 2026-08-04 retest fix): the best-ever multiplier and the soft tier
    # are OFF; only the absolute ceiling fires. relative=True unchanged.
    drift = MetricGuard("m", higher_is_better=False, rel_tolerance=0.1,
                        hard_multiplier=2.0, ceiling=1.0, relative=False)
    assert not drift.is_hard_regression(0.5, best=0.08), (
        "ceiling-only guard fired below its ceiling (the exact failure "
        "that rolled back the 2026-08-04 retest)"
    )
    assert drift.is_hard_regression(1.5, best=0.08), "ceiling did not fire"
    assert not drift.is_soft_regression(0.5, best=0.08), "soft tier not off"
    rel = MetricGuard("m", higher_is_better=False, rel_tolerance=0.1,
                      hard_multiplier=2.0)
    assert rel.is_hard_regression(0.5, best=0.08), "relative guard broken"
    assert rel.is_soft_regression(0.1, best=0.08), "soft tier broken"
    # warn_only (2026-08-05 aug4 fix): DETECTION is unchanged -- the flag
    # strips authority in run_hooks_and_guard (demote to drift_warning),
    # not the predicates. Defaults must stay False so no source is
    # silently demoted.
    wo = MetricGuard("m", higher_is_better=False, rel_tolerance=0.1,
                     hard_multiplier=2.0, warn_only=True)
    assert wo.is_hard_regression(0.5, best=0.08), (
        "warn_only must not change detection -- only authority"
    )
    assert not rel.warn_only and not drift.warn_only, "warn_only default"
    assert DataSource.guard_warn_only is False, "DataSource default"
    # ceiling_breached (2026-08-05 sweep fix): the absolute bound is
    # independent of best-tracking, so the trainer can check it BEFORE the
    # improvement short-circuit -- a first eval already past the ceiling,
    # or a value improving on best while still past it, must both fire
    # (both used to sail through run_hooks_and_guard silently).
    assert drift.ceiling_breached(1.5), "first-eval-above-ceiling missed"
    assert drift.ceiling_breached(1.2), (
        "improving (1.5 -> 1.2) but still above ceiling 1.0 -- must fire"
    )
    assert not drift.ceiling_breached(0.9), "below ceiling must not fire"
    assert not rel.ceiling_breached(99.0), "no ceiling declared: never fires"
    hib = MetricGuard("m", higher_is_better=True, rel_tolerance=0.1,
                      ceiling=0.5)
    assert hib.ceiling_breached(0.4) and not hib.ceiling_breached(0.6), (
        "higher-is-better ceiling must act as a floor"
    )
    checks += 13

    # ---- image noise: deterministic per seed, identity at strength 0
    base_img = Image.new("RGB", (64, 64), (120, 40, 40))
    def png_bytes(img):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    a = png_bytes(noise_image(base_img, random.Random(3), 1.0))
    b = png_bytes(noise_image(base_img, random.Random(3), 1.0))
    assert a == b, "noise_image not deterministic under a fixed seed"
    assert a != png_bytes(base_img), "noise_image(strength=1) changed nothing"
    ident = png_bytes(noise_image(base_img, random.Random(3), 0.0))
    assert ident == png_bytes(base_img.convert("RGB")), "strength 0 not identity"
    # 10% clean pass-through (_SKIP_PROB, 2026-08-04): seed 31's first
    # draw lands inside the gate, so the frame must come back untouched
    # even at full strength (the network must also see uncorrupted boards)
    assert random.Random(31).random() < 0.1, "seed 31 no longer skips"
    skipped = png_bytes(noise_image(base_img, random.Random(31), 1.0))
    assert skipped == png_bytes(base_img.convert("RGB")), (
        "the _SKIP_PROB pass-through did not return a clean frame"
    )
    checks += 4

    with tempfile.TemporaryDirectory(prefix="selftest_t1_") as tmp:
        tmp_dir = Path(tmp)
        # ---- make_image_filter: in-place, successive frames differ
        f1 = _tiny_png(tmp_dir / "f1.png", seed=5)
        f2 = _tiny_png(tmp_dir / "f2.png", seed=5)
        raw = f1.read_bytes()
        filt = make_image_filter(seed=11)
        filt(str(f1))
        filt(str(f2))
        assert f1.read_bytes() != raw, "image_filter did not modify the file"
        assert f1.read_bytes() != f2.read_bytes(), (
            "identical inputs noised identically along one stream"
        )
        checks += 2

        # ---- _rewrite_image_urls
        msgs = [
            {"role": "user", "content": [
                {"type": "image", "url": "/live/frame.png"},
                {"type": "text", "text": "hi"},
            ]},
        ]
        n = _rewrite_image_urls(msgs, {"/live/frame.png": "images/g0.png"})
        assert n == 1 and msgs[0]["content"][0]["url"] == "images/g0.png"
        checks += 1

        # ---- tripwire: fires on a leak (incl. multi-line), silent when clean
        analysis = "The move was poor.\nThe agent ignored the wall at 9."
        leaky = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "context: " + analysis + " more"},
            ]}],
            "target_text": "[FORWARD]",
        }
        clean = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "an innocent player context"},
            ]}],
            "target_text": "[FORWARD]",
        }
        fired = False
        try:
            _assert_no_analyst_leak(leaky, [analysis])
        except RuntimeError:
            fired = True
        assert fired, "tripwire did not fire on an embedded analysis"
        _assert_no_analyst_leak(clean, [analysis])  # must not raise
        checks += 2

        # ---- per-line [ANALYST] tag: write every line, drop any tagged line
        raw = "The move was poor.\nThe agent ignored the wall at 9."
        tagged = tag_analyst_text(raw)
        lines = tagged.splitlines()
        assert len(lines) == 2
        assert all(ln.startswith(ANALYST_TAG + " ") for ln in lines)
        assert tag_analyst_text(tagged) == tagged  # idempotent
        assert is_analyst_text(f"**assistant**: {lines[0]}")
        assert is_analyst_text("(analyst) leftover first-line prefix")
        assert not is_analyst_text("player said [FORWARD]")
        nams_shaped = (
            f"**assistant**: {ANALYST_TAG} (analyst) The player's response\n"
            f"{ANALYST_TAG} - **Agent Position**: (5, 5)\n"
            "player said [FORWARD]\n"
        )
        stripped = strip_analyst_lines(nams_shaped)
        assert ANALYST_TAG not in stripped
        assert "Agent Position" not in stripped
        assert "player said [FORWARD]" in stripped
        leftover = (
            "**assistant**: (analyst) first line of an old untagged blob\n"
            "player said [FORWARD]\n"
        )
        leftover_stripped = strip_analyst_lines(leftover)
        assert "first line" not in leftover_stripped
        assert "player said [FORWARD]" in leftover_stripped
        checks += 1

        # tripwire fires on a tagged fragment even when analysis[:100] is absent
        tagged_fragment = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": (
                    f"context: {ANALYST_TAG} - **Agent Position**: (5, 5)"
                )},
            ]}],
            "target_text": "[FORWARD]",
        }
        fired = False
        try:
            _assert_no_analyst_leak(tagged_fragment, [analysis])
        except RuntimeError:
            fired = True
        assert fired, "tripwire did not fire on a tagged fragment without analysis[:100]"
        _assert_no_analyst_leak(clean, [analysis])  # still silent on clean text
        checks += 1

        # ---- GameTraceSource on a fabricated trace dir
        trace_dir = tmp_dir / "traces_fab"
        img = _tiny_png(trace_dir / "images" / "g0.png", seed=7)
        records = [
            {
                "messages": [{"role": "user", "content": [
                    {"type": "image", "url": "images/g0.png"},
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "thinking WRONG bit [FORWARD]",
                "meta": {"rating": 0.5, "wrong_spans": ["WRONG bit"],
                         "game_won": True, "moves_from_end": 0},
            },
            {   # analyst forgot the rating -> must be dropped
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "[LEFT]",
                "meta": {"rating": None, "wrong_spans": []},
            },
            {   # missing TARGET on a move round -> dropped like missing RATING
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "[CLOCK]",
                "meta": {"rating": 0.5, "wrong_spans": [],
                         "target_missing": True},
            },
            {   # TARGET naming a nonexistent object -> corrupted analysis,
                # dropped exactly like target_missing
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "[ANTICLOCK]",
                "meta": {"rating": 0.5, "wrong_spans": [],
                         "target_invalid": True},
            },
            {   # perception round: TARGET not required, stamped False
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Are you facing the gold?"},
                ]}],
                "target_text": "Yes, dead ahead.",
                "meta": {"rating": 0.5, "wrong_spans": [],
                         "perception": True, "target_missing": False},
            },
        ]
        with open(trace_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        src = GameTraceSource(trace_dir / "traces.jsonl", noise_strength=0.0)
        exs = list(src.examples())
        assert len(exs) == 2, (
            f"expected 2 examples (rating-null + target_missing + "
            f"target_invalid dropped, perception kept, no-key kept), "
            f"got {len(exs)}"
        )
        by_text = {ex.target_text: ex for ex in exs}
        assert "thinking WRONG bit [FORWARD]" in by_text
        assert "Yes, dead ahead." in by_text
        assert "[CLOCK]" not in by_text and "[LEFT]" not in by_text
        assert "[ANTICLOCK]" not in by_text
        ex = by_text["thinking WRONG bit [FORWARD]"]
        assert ex.loss == "ce" and ex.span_weights, ex
        assert ex.messages[0]["content"][0]["url"] == str(img), (
            "image url not resolved against the trace dir"
        )
        # SHAPE: base 1.0, WRONG span at -0.5 (unlikelihood) -- the
        # reply-wide reward must NOT appear here (it would cancel under
        # per-example normalization, train.py SHAPE VS SCALE)
        assert ex.span_weights[0][2] == 1.0, ex.span_weights
        assert ex.span_weights[1][2] == WRONG_SPAN_WEIGHT, ex.span_weights
        # SCALE: every rated record sits at 0.5 (the target-dropped ones
        # still count in the r_bar pre-pass) -> r_bar == 0.5;
        # exp(0) = 1.0 base, + 1.0 win boost at moves_from_end=0
        assert abs(src.rating_baseline - 0.5) < 1e-9, src.rating_baseline
        assert abs(ex.example_weight - 2.0) < 1e-9, ex.example_weight
        perc = by_text["Yes, dead ahead."]
        assert perc.loss == "ce" and abs(perc.example_weight - 1.0) < 1e-9, perc
        checks += 8

        # ---- eat boost through GameTraceSource: derived from
        # gold_collected (no datagen stamp). Hunt to the eat is credited
        # backward; post-eat wandering is not. Sealed eat-to-win
        # (win_kind=gold) is NOT stacked on the win boost.
        eat_dir = tmp_dir / "traces_eat"
        eat_dir.mkdir()
        eat_rows = []
        # lost multi-gold: eat at move 2 of 0..3
        for i in range(4):
            eat_rows.append({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": f"hunt [{i}]",
                "meta": {"rating": 1.0, "wrong_spans": [], "game_won": False,
                         "moves_from_end": None, "win_kind": None,
                         "session_id": "sEat", "game_index": 0,
                         "move_index": i, "gold_collected": 1 if i == 2 else 0},
            })
        # sealed eat-to-win: eat IS the win, two-move game
        for i in range(2):
            eat_rows.append({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": f"sealed [{i}]",
                "meta": {"rating": 1.0, "wrong_spans": [], "game_won": True,
                         "moves_from_end": 1 - i, "win_kind": "gold",
                         "session_id": "sGold", "game_index": 0,
                         "move_index": i, "gold_collected": 1 if i == 1 else 0},
            })
        with open(eat_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for r in eat_rows:
                f.write(json.dumps(r) + "\n")
        esrc = GameTraceSource(eat_dir / "traces.jsonl", noise_strength=0.0)
        by_eat = {ex.target_text: ex.example_weight for ex in esrc.examples()}
        # r_bar = 1.0 over 6 rated records -> base 1.0; + eat 0.5 * 0.95^d
        assert abs(by_eat["hunt [0]"] - (1.0 + 0.5 * 0.95 ** 2)) < 1e-9
        assert abs(by_eat["hunt [1]"] - (1.0 + 0.5 * 0.95)) < 1e-9
        assert abs(by_eat["hunt [2]"] - 1.5) < 1e-9          # spike on the eat
        assert abs(by_eat["hunt [3]"] - 1.0) < 1e-9          # after: no eat credit
        # sealed: win boost only (1.0 * 0.95^d), no extra 0.5
        assert abs(by_eat["sealed [0]"] - (1.0 + 0.95)) < 1e-9
        assert abs(by_eat["sealed [1]"] - 2.0) < 1e-9
        checks += 6

        # Counted-turn duration: [CLOCK 10] then eat uses 0.95**10, not
        # 0.95**1. All-duration-1 (no move_duration key) reproduces today's
        # round-count numbers (the hunt rows above).
        dur_dir = tmp_dir / "traces_duration"
        dur_dir.mkdir()
        dur_rows = []
        for i, (duration, collected) in enumerate([(10, 0), (1, 1)]):
            dur_rows.append({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": f"bigturn [{i}]",
                "meta": {"rating": 1.0, "wrong_spans": [], "game_won": False,
                         "moves_from_end": None, "win_kind": None,
                         "session_id": "sDur", "game_index": 0,
                         "move_index": i,
                         "action": "CLOCK" if i == 0 else "FORWARD",
                         "turn_count": 10 if i == 0 else None,
                         "move_duration": duration,
                         "gold_collected": collected},
            })
        with open(dur_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for r in dur_rows:
                f.write(json.dumps(r) + "\n")
        dsrc = GameTraceSource(dur_dir / "traces.jsonl", noise_strength=0.0)
        by_dur = {ex.target_text: ex.example_weight for ex in dsrc.examples()}
        assert abs(by_dur["bigturn [0]"] - (1.0 + 0.5 * 0.95 ** 10)) < 1e-9
        assert abs(by_dur["bigturn [1]"] - 1.5) < 1e-9
        checks += 2

        # count_off: no ORACLE_WRONG_SCALE; counted token MATCH + digits WRONG
        coff_dir = tmp_dir / "traces_count_off"
        coff_dir.mkdir()
        with open(coff_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "turning [CLOCK 25]",
                "meta": {"action": "CLOCK", "turn_count": 25,
                         "oracle_move": "CLOCK", "oracle_rel_bearing": 0.47,
                         "oracle_ray_hit": False, "rating": 0.0,
                         "wrong_spans": [], "game_won": False,
                         "moves_from_end": None, "session_id": "sOff",
                         "game_index": 0, "move_index": 0},
            }) + "\n")
        csrc = GameTraceSource(coff_dir / "traces.jsonl", noise_strength=0.0)
        cexs = list(csrc.examples())
        assert len(cexs) == 1, len(cexs)
        # r_bar = 0.0; single CLOCK so balance = 1.0; no WRONG_SCALE
        assert abs(cexs[0].example_weight
                   - rating_advantage(0.0, csrc.rating_baseline)) < 1e-9
        assert cexs[0].span_weights[-2][2] == ORACLE_MATCH_SPAN
        assert cexs[0].span_weights[-1][2] == ORACLE_WRONG_SPAN
        checks += 1

        # ---- novelty decay through GameTraceSource (WIP, OFF by default
        # -- novelty=True to enable): three identical consecutive moves in
        # one game -> example_weight scaled by 1.0 / 0.9 / 0.81; the
        # parallel game is unaffected.
        nov_dir = tmp_dir / "traces_novelty"
        nov_dir.mkdir()
        nov_records = []
        for i in range(3):
            nov_records.append({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "move?"},
                ]}],
                "target_text": "turning again [ANTICLOCK]",
                "meta": {"rating": 1.0, "wrong_spans": [], "game_won": False,
                         "moves_from_end": None, "session_id": "sA",
                         "game_index": 0, "move_index": i,
                         "action": "ANTICLOCK"},
            })
        nov_records.append({   # same action, DIFFERENT game: fresh streak
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "move?"},
            ]}],
            "target_text": "turning again [ANTICLOCK]",
            "meta": {"rating": 1.0, "wrong_spans": [], "game_won": False,
                     "moves_from_end": None, "session_id": "sA",
                     "game_index": 1, "move_index": 0,
                     "action": "ANTICLOCK"},
        })
        with open(nov_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for r in nov_records:
                f.write(json.dumps(r) + "\n")
        nsrc = GameTraceSource(nov_dir / "traces.jsonl", novelty=True,
                               noise_strength=0.0)
        # single-action corpus -> balance multiplier exactly 1.0 and
        # r_bar == 1.0 (exp(0) base 1.0), so this measures the decay alone
        assert nsrc.action_balance == {"ANTICLOCK": 1.0}, nsrc.action_balance
        nexs = list(nsrc.examples())
        assert len(nexs) == 4, nexs
        nscales = [x.example_weight for x in nexs]
        assert all(abs(w - e) < 1e-9
                   for w, e in zip(nscales, [1.0, 0.9, 0.81, 1.0])), (
            f"novelty decay wrong through GameTraceSource: {nscales}"
        )
        # span weights stay pure shape (uniform 1.0) -- the decay must
        # ride example_weight or it cancels in the loss
        assert all(x.span_weights[0][2] == 1.0 for x in nexs), nexs
        # OFF BY DEFAULT: the same corpus without the toggle decays nothing
        noff = [x.example_weight
                for x in GameTraceSource(nov_dir / "traces.jsonl",
                                         noise_strength=0.0).examples()]
        assert all(abs(w - 1.0) < 1e-9 for w in noff), (
            f"novelty leaked into a default (novelty=False) source: {noff}"
        )
        checks += 5

        # ---- action balance x novelty through GameTraceSource: mixed
        # actions (3 ANTICLOCK, 1 FORWARD -> mean 2 -> x2/3 and x2), last
        # ANTICLOCK also consecutive-repeated (novelty 0.9); multipliers
        # compose.
        bal_dir = tmp_dir / "traces_balance"
        bal_dir.mkdir()
        bal_actions = ["ANTICLOCK", "FORWARD", "ANTICLOCK", "ANTICLOCK"]
        with open(bal_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for i, action in enumerate(bal_actions):
                f.write(json.dumps({
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "move?"},
                    ]}],
                    "target_text": f"[{action}]",
                    "meta": {"rating": 1.0, "wrong_spans": [],
                             "game_won": False, "moves_from_end": None,
                             "session_id": "sB", "game_index": 0,
                             "move_index": i, "action": action},
                }) + "\n")
        bsrc = GameTraceSource(bal_dir / "traces.jsonl", novelty=True,
                               noise_strength=0.0)
        assert (abs(bsrc.action_balance["ANTICLOCK"] - 2 / 3) < 1e-9
                and abs(bsrc.action_balance["FORWARD"] - 2.0) < 1e-9), (
            bsrc.action_balance
        )
        bscales = [x.example_weight for x in bsrc.examples()]
        # exp-advantage base 1.0 (uniform ratings) x balance, last record
        # additionally x0.9 novelty -- all on example_weight
        expect = [2 / 3, 2.0, 2 / 3, 0.9 * 2 / 3]
        assert all(abs(w - e) < 1e-9 for w, e in zip(bscales, expect)), (
            f"balance x novelty composition wrong: {bscales} != {expect}"
        )
        checks += 2

        # ---- oracle through GameTraceSource: stamped meta -> move-token
        # span modifier + the x0.25 example-scale penalty on "wrong" +
        # the x2 TRANSITION_BOOST on ray-hit rounds (crutch block in
        # game_traces.py); floored ratings are SKIPPED.
        orc_dir = tmp_dir / "traces_oracle"
        orc_dir.mkdir()
        orc_records = [
            # matches the oracle -> [FORWARD] span at ORACLE_MATCH_SPAN;
            # ray hit -> example_weight x TRANSITION_BOOST
            {"action": "FORWARD", "oracle_move": "FORWARD",
             "oracle_rel_bearing": 0.05, "oracle_ray_hit": True,
             "rating": 0.0},
            # contradicts it (turn away) -> [CLOCK] span at
            # ORACLE_WRONG_SPAN and example_weight x ORACLE_WRONG_SCALE
            {"action": "CLOCK", "oracle_move": "ANTICLOCK",
             "oracle_rel_bearing": -0.9, "oracle_ray_hit": False,
             "rating": 0.0},
            # missed forward (turn under ray hit): "wrong" since the
            # 2026-08-11 tightening -> ORACLE_WRONG_SPAN on [CLOCK] and
            # example_weight x ORACLE_WRONG_SCALE x TRANSITION_BOOST
            {"action": "CLOCK", "oracle_move": "FORWARD",
             "oracle_rel_bearing": 0.05, "oracle_ray_hit": True,
             "rating": 0.0},
            # floored rating, no win -> zero scale -> record SKIPPED
            {"action": "FORWARD", "oracle_move": "FORWARD",
             "oracle_rel_bearing": 0.0, "oracle_ray_hit": True,
             "rating": -1.0},
        ]
        with open(orc_dir / "traces.jsonl", "w", encoding="utf-8") as f:
            for i, m in enumerate(orc_records):
                f.write(json.dumps({
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "move?"},
                    ]}],
                    "target_text": f"reasoning [{m['action']}]",
                    "meta": {**m, "wrong_spans": [], "game_won": False,
                             "moves_from_end": None, "session_id": "sC",
                             "game_index": 0, "move_index": i},
                }) + "\n")
        osrc = GameTraceSource(orc_dir / "traces.jsonl", noise_strength=0.0)
        oexs = list(osrc.examples())
        assert len(oexs) == 3, f"floored record not skipped: {len(oexs)}"
        # r_bar = (0 + 0 + 0 - 1)/4 (the floored record still counts in
        # the pre-pass -- it happened); survivors share rating 0.0, so
        # with the balance factored out the scales isolate the oracle
        # penalty and the transition boost
        adv = rating_advantage(0.0, osrc.rating_baseline)
        bal = osrc.action_balance
        assert abs(oexs[0].example_weight - adv * bal["FORWARD"]
                   * TRANSITION_BOOST) < 1e-9, (
            oexs[0].example_weight, adv, bal,
        )
        assert abs(oexs[1].example_weight - adv * bal["CLOCK"]
                   * ORACLE_WRONG_SCALE) < 1e-9, (
            oexs[1].example_weight, adv, bal,
        )
        assert abs(oexs[2].example_weight - adv * bal["CLOCK"]
                   * ORACLE_WRONG_SCALE * TRANSITION_BOOST) < 1e-9, (
            oexs[2].example_weight, adv, bal,
        )
        assert oexs[0].span_weights[-1][2] == ORACLE_MATCH_SPAN, oexs[0]
        assert oexs[1].span_weights[-1][2] == ORACLE_WRONG_SPAN, oexs[1]
        assert oexs[2].span_weights[-1][2] == ORACLE_WRONG_SPAN, oexs[2]
        checks += 7

        # ---- PlayerAnchorSource on the same fabricated dir: trust-region
        # semantics -- EVERY parseable record kept (rating-null included),
        # uniform weights, kd_anchor loss.
        psrc = PlayerAnchorSource(trace_dir / "traces.jsonl",
                                  noise_strength=0.0)
        pexs = list(psrc.examples())
        assert len(pexs) == 5, (
            f"expected 5 anchor examples (rating-null KEPT, "
            f"target_missing/target_invalid KEPT), got {len(pexs)}"
        )
        assert all(x.loss == "kd_anchor" and x.span_weights is None
                   for x in pexs), pexs
        assert abs(psrc.weight - 0.25) < 1e-9, psrc.weight
        # Ceiling-only drift guards (2026-08-04 retest fix): both anchors
        # opt out of the best-ever multiplier and declare absolute bounds.
        assert psrc.guard_relative is False and psrc.guard_ceiling == 1.0, (
            psrc.guard_relative, psrc.guard_ceiling,
        )
        checks += 4

        # ---- AnalystTraceSource: KD anchor semantics on a fabricated file
        analyst_fixtures = [
            {   # usable
                "messages": [{"role": "user", "content": [
                    {"type": "image", "url": "images/g0.png"},
                    {"type": "text", "text": "review this"},
                ]}],
                "target_text": "Solid move. RATING: 0.5",
                "meta": {"rating": 0.5, "wrong_spans": [],
                         "unverified_spans": []},
            },
            {   # rating missing -> KEPT (a KD anchor needs no reward)
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "review this"},
                ]}],
                "target_text": "Forgot the verdict line.",
                "meta": {"rating": None, "wrong_spans": [],
                         "unverified_spans": []},
            },
            {   # hallucinated WRONG quote -> DROPPED by default
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "review this"},
                ]}],
                "target_text": "WRONG: never said this. RATING: -0.5",
                "meta": {"rating": -0.5, "wrong_spans": [],
                         "unverified_spans": ["never said this"]},
            },
        ]
        with open(trace_dir / "analyst_traces.jsonl", "w",
                  encoding="utf-8") as f:
            for r in analyst_fixtures:
                f.write(json.dumps(r) + "\n")
        asrc = AnalystTraceSource(trace_dir / "analyst_traces.jsonl",
                                  examples_per_epoch=100, noise_strength=0.0)
        aexs = list(asrc.examples())
        assert len(aexs) == 2, (
            f"expected 2 analyst examples (1 dropped), got {len(aexs)}"
        )
        assert all(x.loss == "kd" and x.span_weights is None for x in aexs)
        assert all(x.batch_cap == ANALYST_BATCH_CAP for x in aexs), (
            "analyst micro-batch cap missing (2026-09-09 VRAM)"
        )
        assert aexs[0].messages[0]["content"][0]["url"] == str(img), (
            "analyst image url not resolved against the trace dir"
        )
        assert abs(asrc.weight - 100 / 2) < 1e-9, (
            f"quota weight wrong: {asrc.weight}"
        )
        assert asrc.guard_relative is False and asrc.guard_ceiling == 5.0, (
            asrc.guard_relative, asrc.guard_ceiling,
        )
        checks += 2

    # ---- epoch_batches: bucketing separates loss kinds / image counts,
    #      batch sizes bounded, nothing lost
    exs = (
        [TrainingExample([{"role": "user", "content": [
            {"type": "text", "text": "q" * 50}]}], "a", loss="ce")] * 5
        + [TrainingExample([{"role": "user", "content": [
            {"type": "text", "text": "q" * 50}]}], "a", loss="kd")] * 3
        + [TrainingExample([{"role": "user", "content": [
            {"type": "image", "url": "x.png"},
            {"type": "text", "text": "q" * 50}]}], "a", loss="ce")] * 2
    )
    batches = epoch_batches(exs, micro_batch=4, rng=random.Random(0))
    assert sum(len(b) for b in batches) == len(exs), "examples lost in batching"
    for b in batches:
        assert len(b) <= 4
        assert len({x.loss for x in b}) == 1, "mixed loss kinds in a batch"
        assert len({x.declares_image() for x in b}) == 1, (
            "image and text examples share a batch"
        )
    checks += 1

    # ---- epoch_batches: batch_cap (long-target KD sources, e.g.
    #      openthoughts) bounds THEIR batches without touching others
    capped = [TrainingExample([{"role": "user", "content": [
        {"type": "text", "text": "q" * 50}]}], "a", loss="kd", batch_cap=1)
        for _ in range(3)]
    batches = epoch_batches(exs + capped, micro_batch=4,
                            rng=random.Random(0))
    assert sum(len(b) for b in batches) == len(exs) + 3, "capped ex lost"
    for b in batches:
        if b[0].batch_cap is not None:
            assert len(b) <= b[0].batch_cap, "batch_cap not enforced"
            assert all(x.batch_cap == b[0].batch_cap for x in b)
        else:
            assert len(b) <= 4
    checks += 1

    # ---- estimate_steps_per_epoch: batch_cap raises the step count
    #      above naive ceil(n / micro_batch); homogeneous buckets match
    #      epoch_batches exactly (no remainder).
    uncapped = [TrainingExample(
        [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "a", loss="ce", n_tokens=10,
    ) for _ in range(8)]
    capped_src = [TrainingExample(
        [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "a", loss="kd", batch_cap=2, n_tokens=10,
    ) for _ in range(8)]
    est = estimate_steps_per_epoch(
        {"ce": uncapped, "kd": capped_src},
        {"ce": 1.0, "kd": 1.0},
        micro_batch=4, grad_accum=1,
    )
    assert est == 6, est  # ceil(8/4)+ceil(8/2)
    assert est > math.ceil(16 / 4), "estimator ignored batch_cap"
    packed = epoch_batches(uncapped + capped_src, micro_batch=4,
                           rng=random.Random(0))
    assert len(packed) == est, (len(packed), est)
    assert estimate_steps_per_epoch(
        {"ce": uncapped, "kd": capped_src},
        {"ce": 1.0, "kd": 1.0},
        micro_batch=4, grad_accum=2,
    ) == 3
    checks += 1

    # ---- cosine_with_min_lr: extra steps past num_training_steps stay
    #      at peak * lr_floor (HF's unclamped lambda walks back up).
    import torch
    from torch.optim import SGD
    from transformers import get_scheduler
    peak_lr = 1e-3
    planned = 20
    floor_rate = 0.10
    dummy = torch.nn.Parameter(torch.zeros(1))
    opt = SGD([dummy], lr=peak_lr)
    raw = get_scheduler(
        "cosine_with_min_lr", opt,
        num_warmup_steps=int(planned * 0.10),
        num_training_steps=planned,
        scheduler_specific_kwargs={"min_lr_rate": floor_rate},
    )
    held = get_scheduler(
        "cosine_with_min_lr", SGD([torch.nn.Parameter(torch.zeros(1))],
                                  lr=peak_lr),
        num_warmup_steps=int(planned * 0.10),
        num_training_steps=planned,
        scheduler_specific_kwargs={"min_lr_rate": floor_rate},
    )
    _clamp_cosine_scheduler(held, planned)
    for _ in range(planned):
        opt.step()
        raw.step()
        held.step()
    want = peak_lr * floor_rate
    assert abs(held.get_last_lr()[0] - want) < 1e-12, held.get_last_lr()
    for _ in range(8):
        opt.step()
        raw.step()
        held.step()
        assert abs(held.get_last_lr()[0] - want) < 1e-12, held.get_last_lr()
    assert raw.get_last_lr()[0] > want + 1e-8, (
        "unclamped cosine did not rise after planned steps -- test is "
        f"vacuous (raw lr={raw.get_last_lr()[0]}, floor={want})"
    )
    checks += 1

    # ---- planted-error scrambler: deterministic, one labeled change,
    #      span points at the new text
    reply = (
        "OBS: my eye points toward 12 o'clock; the gold is at the top "
        "right, toward 1 o'clock of me.\n"
        "REASON: the gold is slightly to the right of my facing.\n[CLOCK]"
    )
    r1 = scramble_player_reply(reply, random.Random(5))
    assert r1 == scramble_player_reply(reply, random.Random(5)), (
        "scramble_player_reply not deterministic under a fixed seed"
    )
    text1, changes1 = r1
    assert len(changes1) == 1 and text1 != reply, (text1, changes1)
    ch = changes1[0]
    assert {"kind", "span", "old", "new", "within_tolerance"} <= set(ch), ch
    assert text1[ch["span"][0]:ch["span"][1]] == ch["new"], ch
    checks += 1

    # ---- move token: all three corruption modes reachable, each well-formed
    kinds_seen = set()
    for s in range(40):
        t, chs = scramble_move_token(reply, random.Random(s))
        (c,) = chs
        kinds_seen.add(c["kind"])
        assert c["old"] == "[CLOCK]", c
        if c["kind"] == "move_token_replace":
            assert c["new"] in ("[ANTICLOCK]", "[FORWARD]"), c
        elif c["kind"] == "move_token_strip":
            assert c["new"] == "CLOCK" and t.endswith("CLOCK") and "[CLOCK]" not in t, (t, c)
        else:
            assert c["kind"] == "move_token_delete" and c["new"] == "" and "[CLOCK]" not in t, (t, c)
    assert kinds_seen == {
        "move_token_replace", "move_token_strip", "move_token_delete"
    }, kinds_seen
    checks += 1

    # ---- clock: hour always changes; tolerance label = circular shift <= 2
    for s in range(40):
        t, chs = scramble_clock("the gold sits toward 4 o'clock of me",
                                random.Random(s))
        (c,) = chs
        new_hour = int(c["new"].split()[0])
        assert 1 <= new_hour <= 12 and new_hour != 4, c
        shift = min((new_hour - 4) % 12, (4 - new_hour) % 12)
        assert c["shift_hours"] == shift, c
        assert c["within_tolerance"] == (shift <= 2), c
    checks += 1

    # ---- directions: case-preserving swap; the "right = correct" guard;
    #      unchanged-text fallthrough
    t, chs = scramble_directions("Left of me sits the wall.", random.Random(0))
    assert t == "Right of me sits the wall." and chs[0]["new"] == "Right", (t, chs)
    guarded = "That was the right move."
    assert scramble_directions(guarded, random.Random(0)) == (guarded, []), (
        "semantic 'right' was swapped"
    )
    plain = "nothing scrambleable here."
    assert scramble_player_reply(plain, random.Random(0)) == (plain, []), (
        "scramble fabricated a change on inert text"
    )
    checks += 1

    # ---- perception questions: rate honored; groups equiprobable; mirrored
    #      variants within a group near-equal (the direction-balance promise)
    qrng = random.Random(1)
    n_rate = 20_000
    n_q = sum(
        _sample_perception_question(qrng, 0.2) is not None
        for _ in range(n_rate)
    )
    assert abs(n_q / n_rate - 0.2) < 0.02, f"question rate off: {n_q / n_rate}"
    counts: Counter = Counter(
        _sample_perception_question(qrng, 1.0) for _ in range(60_000)
    )
    assert None not in counts, "rate-1.0 draw returned the default question"
    totals = []
    for group in PERCEPTION_QUESTION_GROUPS:
        assert all(isinstance(q, str) and q.strip() for q in group), group
        got = [counts[q] for q in group]
        assert min(got) > 0 and max(got) < 1.15 * min(got), (
            f"unbalanced variants: {dict(zip(group, got))}"
        )
        totals.append(sum(got))
    assert max(totals) < 1.1 * min(totals), f"unbalanced groups: {totals}"
    checks += 1

    # ---- isolate-long VRAM split (encode first; one 12k row does not
    #      force 4x3 or pad shorts to 12k). Then stack_equal_length.
    import torch

    from agent.model import (
        LONG_PREFILL_GPU_BATCH,
        LONG_PREFILL_TOKENS,
        max_gpu_batch_for_lens,
        partition_prefill_batches,
        stack_equal_length,
    )

    t_lo = LONG_PREFILL_TOKENS - 1
    t_hi = LONG_PREFILL_TOKENS
    cap = LONG_PREFILL_GPU_BATCH
    assert partition_prefill_batches([]) == []
    assert partition_prefill_batches([t_lo] * 12) == [list(range(12))]
    assert partition_prefill_batches([t_hi] * 6) == [
        list(range(cap)), list(range(cap, 6)),
    ]
    assert partition_prefill_batches([t_hi, 100, 100]) == [[1, 2], [0]]
    assert partition_prefill_batches([100, t_hi, 100, t_hi, 100]) == [
        [0, 2, 4], [1, 3],
    ]
    assert partition_prefill_batches([t_hi] * 4) == [[0, 1, 2], [3]]
    assert partition_prefill_batches([t_hi]) == [[0]]
    assert max_gpu_batch_for_lens([]) == 1
    assert max_gpu_batch_for_lens([t_lo] * 12) == 12
    assert max_gpu_batch_for_lens([t_hi] * 6) == cap
    assert max_gpu_batch_for_lens([t_hi, 100, 100]) == 2
    assert max_gpu_batch_for_lens([t_hi, t_hi]) == 2
    assert max_gpu_batch_for_lens([t_hi]) == 1
    checks += 1

    # ---- prefix-KV helpers (no GPU)
    from agent.model import (
        expand_kv_cache,
        system_only_messages,
    )
    from training.token_fence import (
        count_example_tokens,
        n_images_in,
        system_prefix_hash,
    )

    sys_m = system_only_messages([
        {"role": "system", "content": [{"type": "text", "text": "dump"}]},
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
    ])
    assert sys_m is not None and sys_m[0]["role"] == "system"
    assert system_only_messages(
        [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    ) is None
    checks += 1

    # HF 5.x DynamicCache shape: layers[].keys / .values, not key_cache.
    class _Layer:
        def __init__(self, keys, values):
            self.keys = keys
            self.values = values

        def batch_repeat_interleave(self, repeats: int) -> None:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)

    class _DynCache:
        def __init__(self, layers):
            self.layers = layers

        def batch_repeat_interleave(self, repeats: int) -> None:
            for layer in self.layers:
                layer.batch_repeat_interleave(repeats)

    k0 = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    v0 = k0 + 10
    cache = _DynCache([_Layer(k0.clone(), v0.clone())])
    solo = expand_kv_cache(cache, 1)
    assert solo is not cache
    assert solo.layers[0].keys.shape[0] == 1
    solo.layers[0].keys[0, 0, 0, 0] = -1
    assert float(cache.layers[0].keys[0, 0, 0, 0]) == 0
    waved = expand_kv_cache(cache, 3)
    assert waved.layers[0].keys.shape[0] == 3
    assert cache.layers[0].keys.shape[0] == 1
    checks += 1

    fence_ex = TrainingExample(
        [{"role": "system", "content": [{"type": "text", "text": "S"}]},
         {"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "ans",
    )
    assert n_images_in(fence_ex.messages) == 0
    assert system_prefix_hash(fence_ex.messages) != "no-system"
    assert system_prefix_hash(
        [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    ) == "no-system"

    class _Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1] * max(1, len(text) // 4)}

    class _Proc:
        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=True):
            return "T" * 16

    n_tok = count_example_tokens(fence_ex, _Tok(), _Proc(), image_soft_tokens=7)
    # prompt 16//4=4, target "ans" 3//4=1, +7*0 images + terminator
    assert n_tok == 4 + 0 + 1 + 1, n_tok
    img_ex = TrainingExample(
        [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "q"},
        ]}],
        "ans",
    )
    assert n_images_in(img_ex.messages) == 1
    assert count_example_tokens(
        img_ex, _Tok(), _Proc(), image_soft_tokens=7
    ) == 4 + 7 + 1 + 1
    from training.timing_est import estimate_full_run, from_completion_times
    assert estimate_full_run(10.0, 2, 1.0, 5) == 13.0
    split = from_completion_times(100.0, [101.0, 102.0, 104.0, 106.0], 2)
    assert split["n_warmup"] == 2 and split["warmup_s"] == 2.0
    assert split["steady_per_item"] == 2.0
    checks += 1

    p1 = TrainingExample(
        [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "a", prefix_hash="aaa",
    )
    p2 = TrainingExample(
        [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "a", prefix_hash="bbb",
    )
    packed = pack_prefix_windows([[p1]] * 5 + [[p2]] * 3, 4, random.Random(0))
    assert len(packed) == 8
    # one window of 4 sharing aaa, then leftover 1+3
    hashes = [b[0].prefix_hash for b in packed]
    assert hashes.count("aaa") == 5 and hashes.count("bbb") == 3
    checks += 1

    # ---- per-round persist: stamp rewrites one game; others untouched
    with tempfile.TemporaryDirectory() as _td:
        p = Path(_td) / "traces.jsonl"
        rows = [
            {"meta": {"session_id": "s1", "game_index": 0, "move_index": 0,
                      "game_won": None, "win_kind": None,
                      "moves_from_end": None}},
            {"meta": {"session_id": "s1", "game_index": 0, "move_index": 1,
                      "game_won": None, "win_kind": None,
                      "moves_from_end": None}},
            {"meta": {"session_id": "s2", "game_index": 0, "move_index": 0,
                      "game_won": None}},
        ]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        n = _stamp_outcome_in_jsonl(
            p, "s1", 0, won=True, win_kind="exit",
            from_end_by_move={0: 10, 1: 0},
        )
        assert n == 2, n
        got = [json.loads(line) for line in p.read_text().splitlines()]
        assert got[0]["meta"]["game_won"] is True
        assert got[0]["meta"]["win_kind"] == "exit"
        assert got[0]["meta"]["moves_from_end"] == 10
        assert got[1]["meta"]["moves_from_end"] == 0
        assert got[2]["meta"]["game_won"] is None
    checks += 1

    # ---- --append resume: unfinished games + settings recovery
    board = {
        "gameSize": 64, "direction": 0.0, "agent_x": 0.5, "agent_y": 0.5,
        "agent_r": 0.05, "gold_r": 0.03, "gold": [[0.8, 0.5]], "walls": [],
    }
    after = _settings_after_action(board, "CLOCK", 1)
    assert after["direction"] != board["direction"]
    assert after["agent_x"] == board["agent_x"]
    assert _settings_after_action(board, None, None)["direction"] == 0.0
    assert _settings_after_action(board, "END_GAME", 1)["direction"] == 0.0
    blob = json.dumps(board)
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "Exact settings for this frame:\n" + blob
         + "\n\nAnalyze."},
    ]}]
    assert _settings_from_messages(msgs)["agent_x"] == 0.5
    assert _settings_from_messages([]) is None
    with tempfile.TemporaryDirectory() as _td:
        tr = Path(_td) / "traces.jsonl"
        an = Path(_td) / "analyst.jsonl"
        rows = [
            {"meta": {"session_id": "u1", "game_index": 3, "move_index": 0,
                      "game_won": None, "settings_after": after}},
            {"meta": {"session_id": "u1", "game_index": 3, "move_index": 1,
                      "game_won": None, "settings_after": after,
                      "action": "FORWARD", "turn_count": 1}},
            {"meta": {"session_id": "done", "game_index": 0, "move_index": 0,
                      "game_won": False}},
            {"meta": {"session_id": "orphan", "game_index": 0, "move_index": 0,
                      "game_won": None}},
        ]
        tr.write_text("".join(json.dumps(r) + "\n" for r in rows))
        an.write_text("")
        jobs = _unfinished_from_traces(tr, an)
        assert len(jobs) == 1, jobs
        assert jobs[0].session_id == "u1" and jobs[0].game_index == 3
        assert jobs[0].next_move == 2
        assert jobs[0].settings["agent_x"] == after["agent_x"]
        # recover via analyst prompt when settings_after is missing
        old = {"meta": {"session_id": "old", "game_index": 1, "move_index": 0,
                        "game_won": None, "action": "CLOCK", "turn_count": 1}}
        tr.write_text(json.dumps(old) + "\n")
        an.write_text(json.dumps({
            "messages": msgs,
            "meta": {"session_id": "old", "game_index": 1, "move_index": 0},
        }) + "\n")
        jobs = _unfinished_from_traces(tr, an)
        assert len(jobs) == 1 and jobs[0].session_id == "old"
        assert jobs[0].settings["direction"] == after["direction"]
    checks += 1
    gp = traces_parser()
    assert gp.parse_args(["--label", "x"]).resume_unfinished is True
    assert gp.parse_args(["--label", "x", "--no-resume-unfinished"]
                         ).resume_unfinished is False
    checks += 1

    # ---- stack_equal_length: equal-length cohort collation. Mixed
    #      lengths are a hard error here; left-pad is left_pad_stack.

    a = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "pixel_values": torch.zeros(1, 2, 2),
    }
    b = {
        "input_ids": torch.tensor([[4, 5, 6]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "pixel_values": torch.ones(1, 2, 2),
    }
    stacked = stack_equal_length([a, b])
    assert stacked["input_ids"].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert stacked["attention_mask"].shape == (2, 3)
    assert stacked["pixel_values"].shape == (2, 2, 2)
    assert torch.equal(stacked["pixel_values"][1], b["pixel_values"][0])
    longer = {
        "input_ids": torch.tensor([[7, 8, 9, 10]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        "pixel_values": torch.ones(1, 2, 2),
    }
    try:
        stack_equal_length([a, longer])
        raise AssertionError("stack_equal_length accepted mixed lengths")
    except ValueError:
        pass
    checks += 1

    # ---- run_weekend checkpoint flag: one name, the old two rejected.
    # --resume-checkpoint used to be a child-only dest the parent ignored
    # (2026-08-16 started from bare HF). --start-checkpoint was the parent
    # dest. Both collapsed to --checkpoint.
    from contextlib import redirect_stderr
    from training.run_weekend import build_parser as weekend_parser

    wp = weekend_parser()
    ns = wp.parse_args(["--checkpoint", "aug13_iter2_step212"])
    assert ns.checkpoint == "aug13_iter2_step212"
    ns = wp.parse_args([])
    assert ns.checkpoint is None
    assert ns.parallel == 12
    ns = wp.parse_args(["--train-iter", "2", "--checkpoint", "parent"])
    assert ns.train_iter == 2 and ns.checkpoint == "parent"
    for argv in (
        ["--start-checkpoint", "aug13_iter2_step212"],
        ["--resume-checkpoint", "aug13_iter2_step212"],
        # the 2026-08-16 form: parent argv with the train.py name
        ["--prefix", "aug16", "--resume-checkpoint", "aug13_iter3_step177"],
        # child mode must not re-open the old dest either
        ["--train-iter", "1", "--resume-checkpoint", "aug13_iter2_step212"],
    ):
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                wp.parse_args(argv)
            raise AssertionError(f"{argv} should have been rejected")
        except SystemExit as exc:
            assert exc.code == 2, (argv, exc.code)
            msg = err.getvalue()
            assert "--checkpoint" in msg, msg
            if "--resume-checkpoint" in argv:
                assert "training.train" in msg, msg
            else:
                assert "renamed" in msg, msg
    checks += 1

    # ---- datagen --multi-gold vs smoke sealed (2026-08-25)
    from training.run_weekend import (
        DATAGEN_ROOM_FLAG, _datagen, _smoke_eval, orchestrate as _orchestrate,
    )
    import inspect as _inspect
    gp = traces_parser()
    assert gp.parse_args(["--label", "x"]).multi_gold is False
    assert gp.parse_args(["--label", "x"]).parallel == 12
    assert gp.parse_args(["--label", "x", "--multi-gold"]).multi_gold is True
    assert DATAGEN_ROOM_FLAG == ["--multi-gold"]
    assert "DATAGEN_ROOM_FLAG" in _inspect.getsource(_datagen)
    assert "_prune_datagen(" not in _inspect.getsource(_orchestrate)
    smoke_src = _inspect.getsource(_smoke_eval)
    assert "DATAGEN_ROOM_FLAG" not in smoke_src
    assert "--multi-gold" not in smoke_src
    checks += 1

    # ---- multi-gold stop / win (eat-gold is NOT a terminal)
    inside = {"agent_x": 0.5, "agent_y": 0.5, "gold": [[0.8, 0.5]],
              "openings": [{"center": [1.0, 0.5]}]}
    empty_open = {"agent_x": 0.5, "agent_y": 0.5, "gold": [],
                  "openings": [{"center": [1.0, 0.5]}]}
    empty_sealed = {"agent_x": 0.5, "agent_y": 0.5, "gold": [],
                    "openings": []}
    assert _sealed_empty(empty_sealed) and not _sealed_empty(empty_open)
    assert _multi_gold_stop(inside, inside, "FORWARD", False) == (
        False, False, None,
    )
    # ate last gold but still inside with an opening: keep playing
    assert _multi_gold_stop(inside, empty_open, "FORWARD", False) == (
        False, False, None,
    )
    assert _multi_gold_stop(empty_sealed, empty_sealed, "END_GAME", False) == (
        True, True, "end_game",
    )
    assert _multi_gold_stop(inside, inside, "END_GAME", False) == (
        True, False, None,
    )
    assert _multi_gold_stop(empty_open, empty_open, "END_GAME", False) == (
        True, False, None,
    )
    assert _multi_gold_stop(empty_open, empty_open, "FORWARD", True) == (
        True, True, "exit",
    )
    assert _multi_gold_stop(inside, inside, "FORWARD", True) == (
        True, False, None,
    )
    checks += 1

    # ---- boundary_openings + new_multi_gold_game (2026-08-12 multi-gold mode)
    from agent.game_io import (
        _SIDE_WALL_WIDTH,
        PLAYER_STOP_PATTERN,
        board_update_line,
        compose_player_question,
        boundary_openings,
        find_bare_move,
        find_invalid_move_token,
        new_multi_gold_game,
        parse_failure_flags,
        parse_move,
        parse_remember_notes,
        truncate_at_first_move_token,
    )
    from agent.memory import (
        _strip_settings,
        board_image_entries,
        format_notepad,
        group_flagged_rows,
        retrieve_context,
        retrieval_enabled,
    )
    # Notebook human-takeover: first bracketed move token ends the reply.
    assert (
        truncate_at_first_move_token("aim then [FORWARD]\njunk after")
        == "aim then [FORWARD]"
    )
    checks += 1
    assert truncate_at_first_move_token("no token here") == "no token here"
    checks += 1
    # Counted-turn parse / stop / truncate / invalid tokens.
    assert parse_move("aim [CLOCK 12]") == ("CLOCK", 12)
    assert parse_move("nudge [CLOCK]") == ("CLOCK", 1)
    assert parse_move("nudge [ANTICLOCK]") == ("ANTICLOCK", 1)
    assert parse_move("[FORWARD 10] then [CLOCK 3]") == ("CLOCK", 3)
    assert parse_move("[FORWARD 10] alone") is None
    assert parse_move("[CLOCK 0]") is None
    assert parse_move("[CLOCK 90]") is None
    assert parse_move("[CLOCK 61]") is None
    assert parse_move("[clock 8]") == ("CLOCK", 8)
    assert parse_move("[FORWARD]") == ("FORWARD", 1)
    assert parse_move("[ANTICLOCK 60]") == ("ANTICLOCK", 60)
    assert find_invalid_move_token("x [FORWARD 10] y") == "[FORWARD 10]"
    assert find_invalid_move_token("[CLOCK 0]") == "[CLOCK 0]"
    assert find_invalid_move_token("[CLOCK 90]") == "[CLOCK 90]"
    assert find_invalid_move_token("[CLOCK 12]") is None
    assert find_bare_move("[FORWARD 10]") is None
    assert find_bare_move("I should ANTICLOCK now") == "ANTICLOCK"
    assert (
        truncate_at_first_move_token("[FORWARD 10] skip [CLOCK 3] junk")
        == "[FORWARD 10] skip [CLOCK 3]"
    )
    import re as _re_stop
    for tok in ("[CLOCK 12]", "[ANTICLOCK 60]", "[CLOCK]", "[FORWARD]",
                "[END_GAME]"):
        assert _re_stop.search(PLAYER_STOP_PATTERN, tok), tok
    for tok in ("[FORWARD 10]", "[CLOCK 0]", "[CLOCK 61]", "[CLOCK 90]"):
        assert _re_stop.search(PLAYER_STOP_PATTERN, tok) is None, tok
    counted_line = board_update_line("CLOCK", 0, 3, count=12)
    assert "[CLOCK 12]" in counted_line and "[CLOCK]" not in counted_line.replace(
        "[CLOCK 12]", ""
    )
    checks += 1
    # Session scratchpad: [REMEMBER key: value] parser, last-one-wins
    # ordering, truncation interplay, board-update line, notepad render.
    assert parse_remember_notes(
        "[REMEMBER target: left gold] then [REMEMBER plan: hug the wall]"
    ) == [("target", "left gold"), ("plan", "hug the wall")]
    checks += 1
    assert parse_remember_notes(
        "[REMEMBER target: a] mid [REMEMBER target: b]"
    ) == [("target", "a"), ("target", "b")]
    checks += 1
    assert parse_remember_notes("[REMEMBER Target: x]") == [("target", "x")]
    checks += 1
    assert parse_remember_notes(
        "[REMEMBER no-colon] [REMEMBER bad key: x] [REMEMBER unclosed: y "
        "[REMEMBER nl: a\nb]"
    ) == []
    checks += 1
    assert parse_remember_notes("[REMEMBER k: keep]drop]") == [("k", "keep")]
    checks += 1
    assert parse_remember_notes("[REMEMBER k:   padded  ]") == [("k", "padded")]
    checks += 1
    assert parse_remember_notes(
        truncate_at_first_move_token(
            "[REMEMBER a: b]\n[FORWARD]\n[REMEMBER c: d]"
        )
    ) == [("a", "b")]
    checks += 1
    # [FLAG failure: note] is a fixed key. ] ends the note. It is not a
    # notepad write, and a different key does not match.
    assert parse_failure_flags(
        "missed.\n[FLAG failure: expected the gold, the move did not eat]"
    ) == [("failure", "expected the gold, the move did not eat")]
    checks += 1
    assert parse_failure_flags(
        "[FLAG failure: first] then [FLAG failure: second]"
    ) == [("failure", "first"), ("failure", "second")]
    checks += 1
    assert parse_failure_flags("[FLAG failure: keep]drop]") == [("failure", "keep")]
    checks += 1
    assert parse_failure_flags("[FLAG failure:   padded  ]") == [("failure", "padded")]
    checks += 1
    assert parse_failure_flags(
        "[FLAG other: x] [FLAG Failure: y] [REMEMBER target: z] [FLAG failure:]"
    ) == []
    checks += 1
    assert parse_failure_flags("[FLAG failure: a\nb]") == []
    checks += 1
    images = board_image_entries([
        {"role": "after", "path": "b.png", "settings_json": "{\"gold\": []}"},
        {"role": "before", "path": "a.png", "settings": {"walls": []}, "gold": []},
    ])
    assert images == [
        {"role": "before", "path": "a.png"},
        {"role": "after", "path": "b.png"},
    ]
    checks += 1
    try:
        board_image_entries([{"role": "before"}])
    except RuntimeError:
        checks += 1
    else:
        raise AssertionError("a snapshot row with no path must raise")
    hidden = _strip_settings({
        "content": "[FLAG failure: missed the gold]",
        "settings_json": "{}",
        "images": [{"role": "before", "path": "a.png", "settings_json": "{}"}],
        "gaze": {"v": 1, "prefill": [0.0, 0.0, 0.5, 0.5]},
    })
    assert "settings_json" not in hidden
    assert hidden["images"] == [{"role": "before", "path": "a.png"}]
    assert hidden["content"] == "[FLAG failure: missed the gold]"
    assert hidden["gaze"]["prefill"] == [0.0, 0.0, 0.5, 0.5]
    checks += 1
    flagged = group_flagged_rows([
        {
            "id": "m1", "content": "looked", "timestamp": 1,
            "metadata": "{}", "role": None, "path": None, "settings_json": None,
        },
        {
            "id": "m2", "content": "[FLAG failure: missed the gold]",
            "timestamp": 2,
            "metadata": '{"failure": "missed the gold", "flagged_for": ["analyst", "user"]}',
            "role": "after", "path": "b.png",
            "settings_json": '{"agent_x": 0.2}',
        },
        {
            "id": "m2", "content": "[FLAG failure: missed the gold]",
            "timestamp": 2,
            "metadata": '{"failure": "missed the gold"}',
            "role": "before", "path": "a.png",
            "settings_json": '{"agent_x": 0.1}',
        },
    ])
    assert flagged == [{
        "id": "m2",
        "content": "[FLAG failure: missed the gold]",
        "failure": "missed the gold",
        "before_message": "[ERROR, no prior message]",
        "after_message": "[FLAG failure: missed the gold]",
        "before_question": "[ERROR, no prior question]",
        "after_question": "",
        "before": {"path": "a.png", "settings": '{"agent_x": 0.1}'},
        "after": {"path": "b.png", "settings": '{"agent_x": 0.2}'},
    }]
    checks += 1
    first = group_flagged_rows([{
        "id": "m0",
        "content": "[FLAG failure: too soon]",
        "timestamp": 1,
        "metadata": (
            '{"failure": "too soon", '
            '"failure_before_message": "[ERROR, no prior message]", '
            '"failure_after_message": "[FLAG failure: too soon]"}'
        ),
        "role": "after", "path": "now.png", "settings_json": "{}",
    }])
    assert first[0]["before_message"] == "[ERROR, no prior message]"
    assert first[0]["after_message"] == "[FLAG failure: too soon]"
    assert first[0]["before_question"] == "[ERROR, no prior question]"
    assert first[0]["after_question"] == ""
    asked = group_flagged_rows([
        {
            "id": "m4",
            "content": "[FLAG failure: missed]",
            "timestamp": 1,
            "metadata": (
                '{"failure": "missed", '
                '"failure_before_question": "Move to your target.", '
                '"failure_after_question": "What happened?", '
                '"failure_before_message": "I move.", '
                '"failure_after_message": "[FLAG failure: missed]"}'
            ),
            "role": "after", "path": "now.png", "settings_json": "{}",
        },
        {
            "id": "m4",
            "content": "[FLAG failure: missed]",
            "timestamp": 1,
            "metadata": "{}",
            "role": "before", "path": "then.png", "settings_json": "{}",
        },
    ])
    assert asked[0]["before_question"] == "Move to your target."
    assert asked[0]["after_question"] == "What happened?"
    assert first[0]["before"] == {
        "error": "[ERROR, no prior image]",
        "settings": "[ERROR, no prior settings]",
    }
    assert first[0]["after"]["path"] == "now.png"
    checks += 1
    try:
        group_flagged_rows([{
            "id": "m3", "content": "[FLAG failure: x]", "timestamp": 1,
            "metadata": '{"failure": "x"}',
            "role": "before", "path": "a.png", "settings_json": "{}",
        }])
    except RuntimeError:
        checks += 1
    else:
        raise AssertionError("a flagged message with no after board must raise")
    eaten = board_update_line("FORWARD", 1, 2)
    assert "[FORWARD]" in eaten and "2 gold(s)" in eaten
    assert "[REMEMBER target:" in eaten
    checks += 1
    uneaten = board_update_line("CLOCK", 0, 3)
    assert "[CLOCK]" in uneaten and "3 gold(s)" in uneaten
    assert "ATE" not in uneaten
    checks += 1
    assert compose_player_question("go", None) == "go"
    eat_q = compose_player_question(
        "did you eat a gold recently",
        {"action": "FORWARD", "gold_collected": 1,
         "gold_remaining": 2, "count": 1},
    )
    assert eat_q.startswith("Board update:")
    assert "ATE a gold" in eat_q and eat_q.endswith("did you eat a gold recently")
    note = "You are playing in a mode where the [END_GAME] move is not available."
    end_q = compose_player_question(
        "next",
        {"action": "END_GAME", "gold_collected": 0,
         "gold_remaining": 1, "count": 1},
        end_game_note=note,
    )
    assert note in end_q and end_q.endswith("next")
    checks += 1
    empty_pad = format_notepad([])
    assert "Your notepad is empty" in empty_pad
    assert "[REMEMBER key: short note]" in empty_pad
    checks += 1
    filled_pad = format_notepad([
        {"key": "target", "value": "the left gold, near the top wall",
         "updated_round": 4},
    ])
    assert "target: the left gold, near the top wall" in filled_pad
    assert "(updated round 4)" in filled_pad
    checks += 1
    # Phase-2 default: get_context dump off; last-K recency + [SEARCH]
    # stay. retrieve_context short-circuits without touching the client.
    import asyncio
    from agent.config import CONFIG
    assert retrieval_enabled() is False
    assert CONFIG.recent_messages_window == 7
    assert CONFIG.player_recent_messages_window == 7
    assert asyncio.run(retrieve_context(None, "q", "sid")) == ""
    checks += 1
    w = _SIDE_WALL_WIDTH
    full = [
        [0.0, 0.0, w, 1.0, 0.0],
        [1.0 - w, 0.0, w, 1.0, 0.0],
        [0.0, 0.0, 1.0, w, 0.0],
        [0.0, 1.0 - w, 1.0, w, 0.0],
    ]
    assert boundary_openings({"walls": full}) == [], boundary_openings({"walls": full})
    checks += 1

    gapped = [
        [0.0, 0.0, w, 1.0, 0.0],
        [0.0, 0.0, 1.0, w, 0.0],
        [0.0, 1.0 - w, 1.0, w, 0.0],
        [1.0 - w, 0.0, w, 0.4, 0.0],
        [1.0 - w, 0.6, w, 0.4, 0.0],
    ]
    ops = boundary_openings({"walls": gapped})
    assert len(ops) == 1, ops
    op = ops[0]
    assert op["side"] == "right", op
    assert abs(op["width"] - 0.2) < 1e-9, op
    assert abs(op["center"][0] - 1.0) < 1e-9, op
    assert abs(op["center"][1] - 0.5) < 1e-9, op
    checks += 1

    none = boundary_openings({"walls": []})
    assert len(none) == 4, none
    assert {o["side"] for o in none} == {"left", "right", "top", "bottom"}
    assert all(abs(o["width"] - 1.0) < 1e-9 for o in none), none
    checks += 1

    rotated = [[0.0, 0.0, w, 1.0, 0.3]]
    try:
        boundary_openings({"walls": rotated})
        raise AssertionError("rotated boundary wall did not raise")
    except ValueError as exc:
        assert "nonzero angle" in str(exc), exc
    checks += 1

    random.seed(20260812)
    g0 = new_multi_gold_game(n_gold=0, opening="forbid")
    assert len(g0.settings.gold) == 0, g0.settings.gold
    assert boundary_openings(game_io_settings := {
        "walls": [list(x) for x in g0.settings.walls]
    }) == [], game_io_settings
    checks += 1
    g2 = new_multi_gold_game(n_gold=2, opening="require")
    assert len(g2.settings.gold) == 2, g2.settings.gold
    assert boundary_openings({"walls": [list(x) for x in g2.settings.walls]})
    checks += 1
    g3 = new_multi_gold_game(n_gold=3, opening="require")
    assert len(g3.settings.gold) == 3, g3.settings.gold
    checks += 1

    # ---- agent_exited: disc contact with the unit-square boundary.
    # Radius toward each tested edge (r=0.05: x=0.96 True, x=0.94 False).
    # Reuse g2 (already a new_multi_gold_game). A fourth factory call here
    # consumes RNG and shifts later rolls -- new_bare_game is not sealed
    # by construction, and used to pass this file's openings==[] assert
    # only because the seed stream happened to land a closed room.
    assert abs(g2.settings.agent_r - 0.05) < 1e-9, g2.settings.agent_r
    g2.settings.agent_x = 0.5
    g2.settings.agent_y = 0.5
    assert not g2.agent_exited()
    g2.settings.agent_x = 0.96
    assert g2.agent_exited()
    g2.settings.agent_x = 0.94
    assert not g2.agent_exited()
    g2.settings.agent_x = 0.04
    assert g2.agent_exited()
    g2.settings.agent_x = 0.06
    assert not g2.agent_exited()
    g2.settings.agent_x = 0.5
    g2.settings.agent_y = 0.96
    assert g2.agent_exited()
    g2.settings.agent_y = 0.94
    assert not g2.agent_exited()
    g2.settings.agent_y = 0.04
    assert g2.agent_exited()
    g2.settings.agent_y = 0.06
    assert not g2.agent_exited()
    checks += 1

    # Counted swivel: one n-step call equals n sequential swivels; position
    # never changes (out of real time).
    d0 = g2.settings.direction
    x0, y0 = g2.settings.agent_x, g2.settings.agent_y
    g2.swivel_clock_n(7)
    assert abs(g2.settings.agent_x - x0) < 1e-12
    assert abs(g2.settings.agent_y - y0) < 1e-12
    n_dir = g2.settings.direction
    assert abs(n_dir - g2.mod2pi(d0 + 7 * math.pi / 30)) < 1e-9
    g2.settings.direction = d0
    for _ in range(7):
        g2.swivel_clock()
    assert abs(g2.settings.direction - n_dir) < 1e-9
    g2.swivel_anticlock_n(7)
    assert abs(g2.mod2pi(g2.settings.direction) - g2.mod2pi(d0)) < 1e-9
    checks += 1

    from agent.multi_gold_session import MultiGoldSelfEvalSession
    from agent.self_eval_session import InteractiveSelfEvalSession
    stub = object.__new__(MultiGoldSelfEvalSession)
    assert MultiGoldSelfEvalSession._parse_player_action(
        stub, "TARGET: none\n[END_GAME]", "answer"
    ) == "END_GAME"
    assert MultiGoldSelfEvalSession._parse_player_action(
        stub, "aiming [CLOCK]", "move"
    ) == "CLOCK"
    # base class now parses [END_GAME] too (legacy: graded, non-terminal)
    base_stub = object.__new__(InteractiveSelfEvalSession)
    assert InteractiveSelfEvalSession._parse_player_action(
        base_stub, "TARGET: none\n[END_GAME]", "answer"
    ) == "END_GAME"
    assert InteractiveSelfEvalSession._parse_player_action(
        base_stub, "aiming [CLOCK 12]", "move"
    ) == "CLOCK"
    assert InteractiveSelfEvalSession._parse_player_move(
        base_stub, "aiming [CLOCK 12]", "move"
    ) == ("CLOCK", 12)
    assert InteractiveSelfEvalSession._parse_player_move(
        base_stub, "nudge [ANTICLOCK]", "move"
    ) == ("ANTICLOCK", 1)
    checks += 1

    from agent import modes
    from agent.memory import ANALYST_TAG, tag_analyst_text, untag_analyst_text

    import asyncio as _asyncio

    async def _off_loop_ping() -> str:
        return "pong"

    async def _off_loop_from_running() -> str:
        return modes._run_off_caller_loop(_off_loop_ping)

    assert _asyncio.run(_off_loop_from_running()) == "pong"
    assert modes._run_off_caller_loop(_off_loop_ping) == "pong"

    import re as _re
    cat_re = _re.compile(r"^core_(player|analyst|s2|fa)_(\d{3})_[a-z0-9_]+$")
    seen_cats: set[str] = set()
    for table, role in (
        (modes.CORE_PLAYER_TIPS, "player"),
        (modes.CORE_ANALYST_TIPS, "analyst"),
        (modes.CORE_S2_TIPS, "s2"),
        (modes.CORE_FAILURE_ANALYST_TIPS, "fa"),
    ):
        for cat, text in table:
            m = cat_re.match(cat)
            assert m, cat
            assert m.group(1) == role, cat
            assert int(m.group(2)) < 500, cat
            assert cat not in seen_cats, cat
            seen_cats.add(cat)
            assert ANALYST_TAG not in text, cat
    checks += 1

    player_map = dict(modes.CORE_PLAYER_TIPS)
    analyst_map = dict(modes.CORE_ANALYST_TIPS)
    play_dump = modes.format_core_tips_dump(
        modes.ROLE_SCENE_PLAY, player_map, set(),
    )
    analyst_dump = modes.format_core_tips_dump(
        modes.ROLE_SCENE_ANALYST, analyst_map, modes.SCENE_ANALYST_EXCLUDE,
    )
    debrief_dump = modes.format_core_tips_dump(
        modes.ROLE_DEBRIEF, analyst_map, modes.DEBRIEF_EXCLUDE,
    )

    assert "PICK ONE TARGET AND COMMIT" in play_dump
    assert "Making a move does NOT end your turn" not in play_dump
    assert "[CLOCK n]" in play_dump
    assert "TARGET: gold, 0" in analyst_dump
    assert "TARGET: openings, 1" in analyst_dump
    assert "TARGET: none" in analyst_dump
    assert "GRADING TURN COUNTS" in analyst_dump
    assert "RATING:" in debrief_dump
    assert "overall_score" not in debrief_dump
    checks += 1

    for dump, role, tips, exclude in (
        (play_dump, modes.ROLE_SCENE_PLAY, player_map, set()),
        (analyst_dump, modes.ROLE_SCENE_ANALYST, analyst_map,
         modes.SCENE_ANALYST_EXCLUDE),
        (debrief_dump, modes.ROLE_DEBRIEF, analyst_map, modes.DEBRIEF_EXCLUDE),
    ):
        assert dump.startswith(role)
        after_role = dump.split("\n\n", 1)[1]
        assert after_role.startswith(modes._CORE_TIPS_HEADING)
        assert dump.count(modes._CORE_TIPS_HEADING) == 1
        lines = dump.split("\n")
        included = [c for c in sorted(tips) if c not in exclude]
        for c in included:
            assert "[" + c + "]" in lines, c
            assert tips[c] in dump, c
        for c in exclude:
            assert "[" + c + "]" not in lines, c
    extra = dict(player_map)
    extra["core_player_500_note"] = "agent-written extra"
    extra_dump = modes.format_core_tips_dump(
        modes.ROLE_SCENE_PLAY, extra, set(),
    )
    extra_lines = extra_dump.split("\n")
    assert "[core_player_500_note]" in extra_lines
    assert extra_dump.index("[core_player_110_search_tool]") < extra_dump.index(
        "[core_player_500_note]"
    )
    from agent.memory import (
        _is_agent_written_core_tip, _unexpected_core_tip_categories,
    )
    assert _is_agent_written_core_tip("core_player_", "core_player_500_note")
    assert _is_agent_written_core_tip("core_analyst_", "core_analyst_500_note")
    assert not _is_agent_written_core_tip("core_player_", "core_player_110_search_tool")
    assert not _is_agent_written_core_tip("core_player_", "core_analyst_500_note")
    assert not _is_agent_written_core_tip("core_player_", "tip_learned_1")
    assert _is_agent_written_core_tip("core_s2_", "core_s2_500_note")
    assert not _is_agent_written_core_tip("core_s2_", "core_player_500_note")
    assert _is_agent_written_core_tip("core_fa_", "core_fa_500_note")
    assert not _is_agent_written_core_tip("core_fa_", "core_s2_500_note")
    assert modes.assemble_tip_prompt(
        dict(modes.CORE_S2_TIPS), "core_s2_", modes.S2_SAVED_TIPS_HEADING,
    ) == modes.SYSTEM_PROMPT_S2
    assert modes.assemble_s2_prompt(dict(modes.CORE_S2_TIPS)) == modes.SYSTEM_PROMPT_S2
    assert modes.assemble_tip_prompt(
        dict(modes.CORE_FAILURE_ANALYST_TIPS), "core_fa_", None,
    ) == modes.SYSTEM_PROMPT_FAILURE_ANALYST
    saved = dict(modes.CORE_S2_TIPS)
    saved["core_s2_500_x"] = "aim again after a miss"
    assembled = modes.assemble_s2_prompt(saved)
    assert assembled.startswith(modes.SYSTEM_PROMPT_S2 + "\n\n" + modes.S2_SAVED_TIPS_HEADING)
    assert assembled.endswith("\n  aim again after a miss")
    from agent.game_io import parse_tip_lines
    assert parse_tip_lines("[TIP: keep the target]") == ["keep the target"]
    assert parse_tip_lines("[TIP: keep]drop]") == ["keep"]
    assert parse_tip_lines("[TIP: a\nb]") == []
    assert parse_tip_lines("[REMEMBER target: x] [FLAG failure: y]") == []
    from pathlib import Path as _Path
    _root = _Path(__file__).resolve().parents[1]
    for _rel in (
        "neural_net/s2_session.py",
        "notebooks/play.ipynb",
        "notebooks/testing_s2.ipynb",
        "notebooks/testing_learn_to_look.ipynb",
        "agent/analyst.py",
        "notebooks/analyst.ipynb",
        "notebooks/testing_llm_sense_of_direction.ipynb",
        "neural_net/direction_probe.py",
    ):
        _text = (_root / _rel).read_text()
        assert "SYSTEM_PROMPT_S2" not in _text, _rel
    _inkling = (_root / "agent" / "inkling.py").read_text()
    _analyst_py = (_root / "agent" / "analyst.py").read_text()
    _analyst_nb = (_root / "notebooks" / "analyst.ipynb").read_text()
    for _needle in (
        "thinkingmachines/Inkling-2-Mini",
        "Qwen/Qwen3.8-27B",
        "google/gemma-4-12B-it",
        "google/gemma-4-31B-it",
        "gpt-6-astra",
        "claude-fable-5-1",
    ):
        assert _needle in _inkling, _needle
        assert _needle in _analyst_nb, _needle
    assert "get_model(self.cfg)" not in _analyst_py
    assert "def reset_to_pre_analyst" in _analyst_py
    assert "load_analyst_model" in _analyst_py
    assert "def load_menu_choice" in _analyst_py
    assert "def analyst_menu_options" in _inkling
    assert "analyst_menu_options" in _analyst_nb
    assert "load_menu_choice" in _analyst_nb
    assert "Reset to pre-analyst" in _analyst_nb
    assert "load_gemma_dir" not in _analyst_nb
    import os as _os
    from neural_net.weight_catalog import list_analyst_models
    with tempfile.TemporaryDirectory() as _tmp:
        _w = _Path(_tmp)
        _full = _w / "full" / "save_a"
        (_full / "gemma").mkdir(parents=True)
        (_full / "gemma" / "gemma_meta.json").write_text("{}")
        (_full / "gemma" / "adapter_config.json").write_text("{}")
        (_full / "s1.pt").write_text("x")
        _adapter = _w / "gemma-4-12b" / "epoch1"
        _adapter.mkdir(parents=True)
        (_adapter / "adapter_config.json").write_text("{}")
        _anchor = _w / "s2" / "anchor"
        _anchor.mkdir(parents=True)
        (_anchor / "adapter_config.json").write_text("{}")
        _both = _w / "runs" / "both"
        (_both / "gemma").mkdir(parents=True)
        (_both / "adapter_config.json").write_text("{}")
        (_both / "gemma" / "gemma_meta.json").write_text("{}")
        _os.utime(_adapter / "adapter_config.json", (2_000_000_000, 2_000_000_000))
        _os.utime(_full / "gemma" / "gemma_meta.json", (1_500_000_000, 1_500_000_000))
        _os.utime(_both / "gemma" / "gemma_meta.json", (1_000_000_000, 1_000_000_000))
        _found = list_analyst_models(_w)
        assert [row[0] for row in _found] == [
            "gemma-4-12b/epoch1",
            "full/save_a",
            "runs/both",
        ], _found
        assert _found[0][1] == _adapter
        assert _found[1][1] == _full / "gemma"
        assert _found[2][1] == _both / "gemma"
    _loop_py = (_root / "neural_net" / "loop.py").read_text()
    _direction = (_root / "neural_net" / "direction_probe.py").read_text()
    _direction_nb = json.loads(
        (
            _root / "notebooks" / "testing_llm_sense_of_direction.ipynb"
        ).read_text()
    )
    _direction_src = "".join(
        "".join(cell.get("source", [])) for cell in _direction_nb["cells"]
    )
    assert "def generate_s2_reply" in _loop_py
    assert "generate_s2_reply" in _direction
    assert "S1S2" not in _direction
    assert "run_s1" not in _direction
    assert "S1S2" not in _direction_src
    assert "direction_menu_options" in _direction_src
    assert 'value="inkling-2-mini"' in _direction_src
    assert (
        'DIRECTION_KEYS = ("inkling-2-mini", "gemma-4-31b", "gemma-4-12b")'
        in _direction
    )
    from neural_net.direction_probe import direction_menu_options
    with tempfile.TemporaryDirectory() as _dir_tmp:
        _dw = _Path(_dir_tmp)
        _save = _dw / "full" / "joint"
        (_save / "gemma").mkdir(parents=True)
        (_save / "s1.pt").write_text("x")
        (_save / "localizer.pt").write_text("x")
        (_save / "coord_embed.pt").write_text("x")
        (_save / "train_meta.json").write_text("{}")
        _menu = direction_menu_options(_dw)
        assert [row[1] for row in _menu[:3]] == [
            "inkling-2-mini", "gemma-4-31b", "gemma-4-12b",
        ], _menu
        assert _menu[3][0] == "full/joint"
        assert _menu[3][1] == "full:" + str(_save)
    assert _unexpected_core_tip_categories(
        "core_player_",
        {"core_player_010_x"},
        {
            "core_player_010_x",
            "core_player_030_scene_scope",
            "core_player_500_note",
        },
    ) == ["core_player_030_scene_scope"]
    from agent.analyst import (
        format_gaze_summary,
        format_gaze_window,
        image_cap_refusal,
        parse_analyst_call,
    )
    from agent.game_io import fmt3
    assert fmt3(0.5) == "0.500"
    assert fmt3((0.1, 2)) == ["0.100", 2]
    assert fmt3({
        "gameSize": 768, "name": "room", "agent_x": 0.5,
        "gold": [[0.25, 1.0]],
    }) == {
        "gameSize": 768, "name": "room", "agent_x": "0.500",
        "gold": [["0.250", "1.000"]],
    }
    assert parse_analyst_call("[LOAD 7: bs as]")[0] == {
        "tool": "LOAD", "n": 7, "parts": ["bs", "as"],
    }
    assert parse_analyst_call("[DROP ALL]")[0] == {
        "tool": "DROP", "n": None, "parts": None,
    }
    assert parse_analyst_call("[GAZE 3]")[0] == {
        "tool": "GAZE", "n": 3, "window": None,
    }
    assert parse_analyst_call("[GAZE 3: 8-13]")[0]["window"] == ("range", 8, 13)
    assert parse_analyst_call("[GAZE 3: -5]")[0]["window"] == ("tail", 5, None)
    assert parse_analyst_call("[NOTE k: v]")[0] == {
        "tool": "NOTE", "key": "k", "text": "v",
    }
    assert parse_analyst_call("[ load 7 : bs as ]")[0]["parts"] == ["bs", "as"]
    assert parse_analyst_call("no tool")[0] is None
    loaded = {3: {"bi", "ai"}, 7: {"bi", "ai"}}
    refusal = image_cap_refusal(loaded, 8, {"bi"}, cap=4)
    assert refusal == (
        "4 images are loaded: 3 before, 3 after, 7 before, 7 after. "
        "Drop one first."
    )
    assert image_cap_refusal({1: {"bi"}}, 2, {"bi"}, cap=4) is None
    gaze_text = "right gold]\nmove there.\n[MOVE]"
    pieces = ["right gold]", "\n", "move there.", "\n", "[MOVE]"]
    spans = []
    cursor = 0
    for piece in pieces:
        spans.append([cursor, cursor + len(piece)])
        cursor += len(piece)
    reads = [
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.0, 0.0],
        [0.5, 0.5, 0.6994, 0.4212],
        [0.1, 0.2, 0.0, 0.0],
        [0.51234, 0.30111, 0.70049, 0.42001],
    ]
    trace = {
        "v": 1,
        "chars": len(gaze_text),
        "prefill": [0.51234, 0.3006, 0.4982, 0.2874],
        "spans": spans,
        "reads": reads,
    }
    summary = format_gaze_summary(3, gaze_text, trace)
    assert summary.splitlines()[0] == "gaze, memory 3, BEFORE message (5 tokens):"
    assert 'line 1 "right gold]"' in summary
    assert 'line 2 "move there."' in summary
    assert 'line 3 "[MOVE]"' in summary
    assert "s=(0.512, 0.301)" in summary
    assert "v=(0.700, 0.420)" in summary
    assert summary.endswith("On a move, S1 walked toward that v.")
    window = format_gaze_window(3, gaze_text, trace, ("range", 8, 13))
    assert "clipped to nothing; that range is past the end." in window
    shown = format_gaze_window(3, gaze_text, trace, ("range", 2, 13))
    assert "tokens 2-4 of 5:" in shown
    assert "clipped to 2-4 of 5." in shown
    assert "(0.699, 0.421)" in shown
    tail = format_gaze_window(3, gaze_text, trace, ("tail", 2, None))
    assert "tokens 3-4 of 5:" in tail
    assert "clipped" not in tail
    checks += 1

    analyst_cats = {c for c, _ in modes.CORE_ANALYST_TIPS}
    assert modes.SCENE_ANALYST_EXCLUDE <= analyst_cats
    assert modes.DEBRIEF_EXCLUDE <= analyst_cats
    checks += 1

    for cat, text in modes.CORE_ANALYST_TIPS:
        assert untag_analyst_text(tag_analyst_text(text)) == text, cat
    checks += 1

    from agent.game_io import (
        apply_edited_settings_dict,
        parse_notepad_edit,
        parse_settings_edit_json,
        reconcile_walls_to_openings,
        settings_from_dict, settings_json_with_openings,
        settings_to_dict,
        validate_openings,
    )
    from agent import memory as memmod
    # g0 is opening="forbid" (asserted sealed above). new_bare_game is
    # not a sealed factory -- random_side_walls may leave a gap.
    sealed = settings_to_dict(g0.settings)
    assert sealed["openings"] == [], sealed["openings"]
    gapped_settings = settings_from_dict({
        "gameSize": 64, "direction": 0.0, "agent_x": 0.5, "agent_y": 0.5,
        "agent_r": 0.05, "gold_r": 0.03, "gold": [], "walls": gapped,
    })
    ser = settings_to_dict(gapped_settings)
    assert ser["openings"] == boundary_openings({"walls": gapped})
    roundtrip = settings_from_dict(ser)
    assert [list(w) for w in roundtrip.walls] == [list(w) for w in gapped_settings.walls]
    assert "openings" in memmod._SETTINGS_LEAK_KEYS
    scrubbed = memmod._strip_settings_from_text('"openings": [{"side": "left"}]')
    assert "left" not in scrubbed, scrubbed
    assert "<redacted>" in scrubbed, scrubbed
    checks += 1

    old_json = json.dumps({
        "gameSize": 64, "direction": 0.0, "agent_x": 0.5, "agent_y": 0.5,
        "agent_r": 0.05, "gold_r": 0.03, "gold": [], "walls": gapped,
    })
    assert "openings" not in json.loads(old_json)
    filled = settings_json_with_openings(old_json)
    assert json.loads(filled)["openings"] == boundary_openings({"walls": gapped})
    already = json.dumps(ser)
    assert settings_json_with_openings(already) is already
    assert settings_json_with_openings(None) is None
    checks += 1

    # Hand-edited openings -> walls. Roundtrip on sealed / gapped fixtures;
    # a full side-wall overlapping a right-side gap is split.
    def _ops_key(o):
        return (o["side"], round(o["from"][0], 9), round(o["from"][1], 9),
                round(o["to"][0], 9), round(o["to"][1], 9))

    def _ops_eq(a, b):
        return sorted(a, key=_ops_key) == sorted(b, key=_ops_key)

    sealed_ops = []
    walls_sealed = reconcile_walls_to_openings(full, sealed_ops)
    assert _ops_eq(boundary_openings({"walls": walls_sealed}), sealed_ops)
    gapped_ops = boundary_openings({"walls": gapped})
    walls_gapped = reconcile_walls_to_openings(gapped, gapped_ops)
    assert _ops_eq(boundary_openings({"walls": walls_gapped}), gapped_ops)
    hand_gap = [{
        "side": "right", "from": [1.0, 0.4], "to": [1.0, 0.6],
    }]
    split = reconcile_walls_to_openings(full, hand_gap)
    recovered = boundary_openings({"walls": split})
    assert _ops_eq(recovered, boundary_openings({"walls": gapped})), recovered
    scalar_gap = [{"side": "right", "center": 0.5, "width": 0.2}]
    assert _ops_eq(
        boundary_openings({"walls": reconcile_walls_to_openings(full, scalar_gap)}),
        boundary_openings({"walls": gapped}),
    )
    xy_gap = [{"side": "right", "center": [1.0, 0.5], "width": 0.2}]
    assert _ops_eq(
        boundary_openings({"walls": reconcile_walls_to_openings(full, xy_gap)}),
        boundary_openings({"walls": gapped}),
    )
    # Interior wall (center block) survives; openings still just the gap.
    with_interior = gapped + [[0.4, 0.4, 0.2, 0.2, 0.0]]
    kept = reconcile_walls_to_openings(with_interior, gapped_ops)
    assert any(
        abs(float(w[0]) - 0.4) < 1e-9 and abs(float(w[2]) - 0.2) < 1e-9
        for w in kept
    ), kept
    try:
        validate_openings([{"side": "left", "from": [0.0, 0.0], "to": [0.0, 0.5]},
                           {"side": "left", "from": [0.0, 0.4], "to": [0.0, 0.8]}])
        raise AssertionError("overlapping openings did not raise")
    except ValueError as exc:
        assert "overlapping" in str(exc), exc
    try:
        parse_settings_edit_json("{")
        raise AssertionError("bad settings JSON did not raise")
    except ValueError as exc:
        assert "not valid" in str(exc), exc
    edited = {
        "gameSize": 64, "direction": 0.0, "agent_x": 0.5, "agent_y": 0.5,
        "agent_r": 0.05, "gold_r": 0.03, "gold": [], "walls": full,
        "openings": hand_gap,
    }
    rebuilt_game = apply_edited_settings_dict(edited)
    assert getattr(rebuilt_game.settings, "openings", None) is None
    assert _ops_eq(
        settings_to_dict(rebuilt_game.settings)["openings"],
        boundary_openings({"walls": gapped}),
    )
    try:
        apply_edited_settings_dict({k: v for k, v in edited.items()
                                    if k != "openings"})
        raise AssertionError("missing openings did not raise")
    except ValueError as exc:
        assert "openings must be present" in str(exc), exc
    assert parse_notepad_edit("{}") == {}
    assert parse_notepad_edit('{"Target": "left gold"}') == {
        "target": "left gold"
    }
    try:
        parse_notepad_edit('{"bad key": "x"}')
        raise AssertionError("bad notepad key did not raise")
    except ValueError as exc:
        assert "bad scratchpad key" in str(exc), exc
    try:
        parse_notepad_edit("[1, 2]")
        raise AssertionError("notepad array did not raise")
    except ValueError as exc:
        assert "object" in str(exc), exc
    checks += 1

    import base64
    import pickle
    import zlib

    from training.lcb_compare import (
        choose_problems,
        decode_tests,
        extract_program,
        first_ls_name,
        grade_solution,
        select_full_save,
        stdout_match,
    )
    _he_rows = [{"task_id": f"HumanEval/{i}"} for i in range(10)]
    _he_first, _he_first_sel = choose_problems(
        _he_rows, limit=3, random_n=None, seed=None,
    )
    assert [row["task_id"] for row in _he_first] == [
        "HumanEval/0", "HumanEval/1", "HumanEval/2",
    ]
    assert _he_first_sel["mode"] == "first" and _he_first_sel["seed"] is None
    _he_a, _he_a_sel = choose_problems(
        _he_rows, limit=None, random_n=4, seed=1,
    )
    _he_a2, _ = choose_problems(_he_rows, limit=None, random_n=4, seed=1)
    _he_b, _he_b_sel = choose_problems(
        _he_rows, limit=None, random_n=4, seed=None,
    )
    assert [row["task_id"] for row in _he_a] == [
        row["task_id"] for row in _he_a2
    ]
    assert _he_a_sel["seed"] == 1 and _he_b_sel["seed"] == 0
    assert len(_he_a) == 4 and len({row["task_id"] for row in _he_a}) == 4
    assert [row["task_id"] for row in _he_a] != [
        "HumanEval/0", "HumanEval/1", "HumanEval/2", "HumanEval/3",
    ]
    assert [row["task_id"] for row in _he_a] != [
        row["task_id"] for row in _he_b
    ]
    try:
        choose_problems(_he_rows, limit=2, random_n=2, seed=None)
        raise AssertionError("limit and random together did not raise")
    except ValueError as exc:
        assert "not both" in str(exc), exc
    try:
        choose_problems(_he_rows, limit=None, random_n=None, seed=3)
        raise AssertionError("seed without random did not raise")
    except ValueError as exc:
        assert "--seed" in str(exc), exc
    assert extract_program(
        "```python\ndef add(a, b):\n    return a + b\n```"
    ) == "def add(a, b):\n    return a + b"
    assert stdout_match("3\n", "3")
    assert stdout_match("1.0 2\n", "1 2")
    assert not stdout_match("4\n", "3")
    _he_packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps([
        {"input": "1\n", "output": "2", "testtype": "stdin"},
    ])))).decode()
    assert decode_tests(_he_packed, "t", "private")[0]["output"] == "2"
    _he_stdin = [{"input": "2\n", "output": "3", "testtype": "stdin"}]
    _he_ok, _he_reason = grade_solution(
        "print(int(input()) + 1)\n", _he_stdin, None, 5.0,
    )
    assert _he_ok, _he_reason
    _he_bad, _he_bad_reason = grade_solution(
        "print(0)\n", _he_stdin, None, 5.0,
    )
    assert not _he_bad and "wrong answer" in _he_bad_reason, _he_bad_reason
    _he_fn = [{
        "input": "[1, 2]\n3",
        "output": "6",
        "testtype": "functional",
    }]
    _he_ok, _he_reason = grade_solution(
        "class Solution:\n"
        "    def add(self, nums, extra):\n"
        "        return sum(nums) + extra\n",
        _he_fn, "add", 5.0,
    )
    assert _he_ok, _he_reason
    _he_bad, _he_bad_reason = grade_solution(
        "class Solution:\n"
        "    def add(self, nums, extra):\n"
        "        return 0\n",
        _he_fn, "add", 5.0,
    )
    assert not _he_bad and "wrong answer" in _he_bad_reason, _he_bad_reason
    _he_ok, _he_reason = grade_solution(
        "def pair(a):\n    return (a, a)\n",
        [{"input": "1", "output": "[1, 1]", "testtype": "functional"}],
        "pair", 5.0,
    )
    assert _he_ok, _he_reason
    _he_hung, _he_hung_reason = grade_solution(
        "import time\ntime.sleep(30)\n", _he_stdin, None, 0.4,
    )
    assert not _he_hung and _he_hung_reason == "timeout", _he_hung_reason
    with tempfile.TemporaryDirectory() as _he_tmp:
        _he_root = _Path(_he_tmp)
        (_he_root / "m_later" / "gemma").mkdir(parents=True)
        (_he_root / "m_later" / "gemma" / "gemma_meta.json").write_text("{}")
        (_he_root / "a_first" / "gemma").mkdir(parents=True)
        (_he_root / "a_first" / "gemma" / "gemma_meta.json").write_text("{}")
        (_he_root / "0_note.txt").write_text("x")
        assert first_ls_name(_he_root) == "0_note.txt"
        try:
            select_full_save(_he_root, None)
            raise AssertionError("a leading file was accepted as a full save")
        except RuntimeError as exc:
            assert "not a directory" in str(exc), exc
        (_he_root / "0_note.txt").unlink()
        assert select_full_save(_he_root, None) == _he_root / "a_first"
        assert select_full_save(_he_root, "m_later") == _he_root / "m_later"
    _he_src = (_root / "training" / "lcb_compare.py").read_text()
    assert "enable_thinking=False" in _he_src
    assert "do_sample=False" in _he_src
    assert "localizer" not in _he_src.split("def _load_finetune")[1].split("def _unload")[0]
    assert "S1S2" not in _he_src
    checks += 1

    # ---- sports learning: Localizer Gaussian head, legacy load, draw_mark, [MARK] helpers
    import math as _math
    import numpy as _np
    from PIL import Image as _PILImage

    from agent.modes import (
        CORE_S2_TIPS,
        S2_MARK_TOKEN,
        _BLOCK_S2_MARK,
        ends_with_mark,
    )
    from neural_net.localizer import (
        DEFAULT_V_STD,
        GRID_CELLS,
        MAX_COORD_OFFSET,
        MAX_V_STD,
        MIN_V_STD,
        Localizer,
        sample_v,
        v_log_prob,
    )
    from neural_net.loop import (
        GenerateResult,
        _clamp_mark,
        _combined_continuation_codes,
        _extend_encoded_with_reply,
        _new_mark_close,
        _replace_image,
        _resolve_move_v,
        _summarize_v_std,
        format_v_std,
    )
    from neural_net.render import MARK_COLOR, draw_mark
    from neural_net.s2 import GemmaS2, _readout_coords, load_localizer_state

    _s2_cats = [cat for cat, _tip in CORE_S2_TIPS]
    assert "core_s2_045_mark" in _s2_cats
    assert _s2_cats.index("core_s2_040_look_move") < _s2_cats.index("core_s2_045_mark")
    assert _s2_cats.index("core_s2_045_mark") < _s2_cats.index("core_s2_050_move_report")
    assert dict(CORE_S2_TIPS)["core_s2_045_mark"] == _BLOCK_S2_MARK
    assert S2_MARK_TOKEN in _BLOCK_S2_MARK
    assert GemmaS2("gemma-4-12b").sample_v is True

    _loc = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    _grid = torch.randn(2, GRID_CELLS, 16)
    _query = torch.randn(2, 3, 16)
    _coords2, _logits2 = _loc(_grid, _query)
    _coords3, _logits3, _vstd = _loc.forward_dist(_grid, _query)
    assert _coords2.shape == (2, 3, 4) and _logits2.shape == (2, 3, 2, GRID_CELLS)
    assert torch.allclose(_coords2, _coords3) and torch.allclose(_logits2, _logits3)
    assert _vstd.shape == (2, 3, 1)
    assert torch.allclose(
        _vstd, torch.full_like(_vstd, DEFAULT_V_STD), atol=1e-6,
    ), _vstd
    assert MAX_V_STD == 0.25 and MAX_COORD_OFFSET == 0.25

    # Smooth tanh offset bound keeps coords well inside CoordEmbedder [-1, 2]
    _loc_bound = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    with torch.no_grad():
        _loc_bound.offset[0].bias.fill_(100.0)
        _loc_bound.offset[1].bias.fill_(-100.0)
    _cb, _, _ = _loc_bound.forward_dist(_grid, _query)
    assert float(_cb.min()) > -MAX_COORD_OFFSET - 1e-5, float(_cb.min())
    assert float(_cb.max()) < 1.0 + MAX_COORD_OFFSET + 1e-5, float(_cb.max())

    # Smooth sigmoid v_std stays inside [MIN_V_STD, MAX_V_STD] and keeps non-zero grad
    for _raw_b in (8.0, -8.0):
        _loc_bound.zero_grad(set_to_none=True)
        with torch.no_grad():
            _loc_bound.v_std_head[-1].weight.zero_()
            _loc_bound.v_std_head[-1].bias.fill_(_raw_b)
        _, _, _sb = _loc_bound.forward_dist(_grid, _query)
        assert float(_sb.min()) > MIN_V_STD and float(_sb.max()) < MAX_V_STD
        _sb.mean().backward()
        _bgrad = _loc_bound.v_std_head[-1].bias.grad
        assert _bgrad is not None and float(_bgrad.abs().item()) > 0.0
    for _raw_ext in (50.0, -50.0):
        with torch.no_grad():
            _loc_bound.v_std_head[-1].bias.fill_(_raw_ext)
        _, _, _sext = _loc_bound.forward_dist(_grid, _query)
        assert torch.isfinite(_sext).all()
        assert float(_sext.min()) >= MIN_V_STD - 1e-7
        assert float(_sext.max()) <= MAX_V_STD + 1e-7

    _gen = torch.Generator().manual_seed(0)
    _sampled, _lp = sample_v(_coords3, _vstd, generator=_gen)
    assert torch.equal(_sampled[..., 0:2], _coords3[..., 0:2])
    assert not torch.equal(_sampled[..., 2:4], _coords3[..., 2:4])
    assert float(_sampled[..., 2:4].min()) >= 0.0
    assert float(_sampled[..., 2:4].max()) <= 1.0
    assert _lp.shape == (2, 3)

    _m = torch.tensor([[0.4, 0.6]], requires_grad=True)
    _s = torch.tensor([[0.05]], requires_grad=True)
    _pt = torch.tensor([[0.45, 0.50]])
    _got_lp = v_log_prob(_pt, _m, _s)
    _expected_lp = (
        -0.5 * (((0.45 - 0.4) / 0.05) ** 2 + ((0.50 - 0.6) / 0.05) ** 2)
        - 2.0 * _math.log(0.05)
        - _math.log(2.0 * _math.pi)
    )
    assert abs(float(_got_lp.item()) - _expected_lp) < 1e-5, (
        float(_got_lp.item()), _expected_lp,
    )
    (-_got_lp).backward()
    assert _m.grad is not None and torch.isfinite(_m.grad).all()
    assert float(_m.grad.abs().sum()) > 0.0
    assert _s.grad is not None and torch.isfinite(_s.grad).all()
    assert float(_s.grad.abs().sum()) > 0.0

    # Legacy pre-v_std_head state_dict loads cleanly with default 0.05; bad keys raise
    _legacy_sd = {
        k: v.clone()
        for k, v in _loc.state_dict().items()
        if not k.startswith("v_std_head.")
    }
    _loc2 = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    load_localizer_state(_loc2, _legacy_sd, path="legacy.pt")
    _c_leg, _l_leg, _std_leg = _loc2.forward_dist(_grid, _query)
    assert torch.allclose(_c_leg, _coords3, atol=1e-6)
    assert torch.allclose(
        _std_leg, torch.full_like(_std_leg, DEFAULT_V_STD), atol=1e-6,
    )
    try:
        load_localizer_state(
            _loc2, {**_legacy_sd, "bogus.weight": torch.zeros(1)}, path="bad.pt",
        )
        raise AssertionError("unexpected localizer key did not raise")
    except RuntimeError as exc:
        assert "unexpected" in str(exc), exc
    _partial_sd = dict(_loc.state_dict())
    del _partial_sd["v_std_head.2.bias"]
    try:
        load_localizer_state(_loc2, _partial_sd, path="partial.pt")
        raise AssertionError("partial v_std_head did not raise")
    except RuntimeError as exc:
        assert "missing" in str(exc), exc

    # Blue dot rendering (y-up, gold radius, non-mutating)
    _blank = _np.full((128, 128, 3), 255, dtype=_np.uint8)
    _marked = draw_mark(_blank, (0.25, 0.75), gold_r=1.0 / 16)
    assert int(_blank.min()) == 255
    assert tuple(int(v) for v in _marked[32, 32]) == MARK_COLOR
    assert tuple(int(v) for v in _marked[110, 110]) == (255, 255, 255)
    _top = draw_mark(_blank, (0.5, 0.9), gold_r=1.0 / 16)
    assert tuple(int(v) for v in _top[12, 64]) == MARK_COLOR
    assert tuple(int(v) for v in _top[115, 64]) == (255, 255, 255)

    # [MARK] parsing, duplicate-whitespace guard, image replacement, continuation codes
    assert ends_with_mark("Aiming here\n[MARK]")
    assert ends_with_mark("Aiming here\n[MARK]  \n")
    assert not ends_with_mark("Aiming here [MARK] done")
    _hit1, _end1 = _new_mark_close("Look [MARK]", 0)
    assert _hit1 and _end1 == len("Look [MARK]")
    _hit_ws, _end_ws = _new_mark_close("Look [MARK]\n  ", _end1)
    assert not _hit_ws and _end_ws == _end1
    _hit2, _end2 = _new_mark_close("Look [MARK]\nAgain [MARK]", _end_ws)
    assert _hit2 and _end2 > _end1

    _pil = _PILImage.fromarray(_marked, mode="RGB")
    _orig_msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "mark gold"},
                {"type": "image", "path": "/tmp/old.png"},
            ],
        },
    ]
    _rep_msgs = _replace_image(_orig_msgs, _pil)
    assert _orig_msgs[1]["content"][1].get("path") == "/tmp/old.png"
    _img_parts = [p for p in _rep_msgs[1]["content"] if p.get("type") == "image"]
    assert len(_img_parts) == 1 and _img_parts[0].get("image") is _pil
    assert "path" not in _img_parts[0]

    _enc = {
        "input_ids": torch.tensor([[10, 11, 12, 13]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 0]]),
    }
    _ext = _extend_encoded_with_reply(_enc, [20, 21])
    assert _ext["input_ids"].tolist() == [[10, 11, 12, 13, 20, 21]]
    assert _ext["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1]]
    assert _ext["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0]]
    _cont_codes = _combined_continuation_codes(
        ([1], [[0.1, 0.2, 0.3, 0.4]]),
        4,
        [0.5, 0.5, 0.6, 0.7],
        [
            {"s": [0.5, 0.5], "v": [0.8, 0.9]},
            {"s": [0.5, 0.5], "v": [0.2, 0.3]},
        ],
        torch.device("cpu"),
    )
    assert _cont_codes is not None
    _cc, _cp = _cont_codes
    assert _cp.tolist() == [[1, 4, 5]]
    assert torch.allclose(_cc[0, 1], torch.tensor([0.5, 0.5, 0.6, 0.7]))
    assert torch.allclose(_cc[0, 2], torch.tensor([0.5, 0.5, 0.8, 0.9]))

    # Mark v-override, clamping, persistence vs clear-on-move
    assert _clamp_mark([-0.2, 1.3]) == [0.0, 1.0]
    assert _resolve_move_v(None, [0.2, 0.3]) == [0.2, 0.3]
    assert _resolve_move_v([0.7, 0.8], [0.2, 0.3]) == [0.7, 0.8]
    _res_persisted = GenerateResult(
        text="Marked [MARK]", n_tokens=2, n_s1_steps=0, log_path="x",
        moved=False, ended=False, v=None, move=None,
        mark=[0.7, 0.8], marks=[[0.4, 0.4], [0.7, 0.8]], final_v=[0.2, 0.3],
    )
    assert _res_persisted.effective_v == [0.7, 0.8]
    _res_moved = GenerateResult(
        text="Go [MOVE]", n_tokens=2, n_s1_steps=5, log_path="x",
        moved=True, ended=False, v=[0.7, 0.8], move=None,
        mark=None, marks=[], final_v=[0.2, 0.3],
        sampled_v=True, v_std=0.05, v_std_range=(0.05, 0.05),
    )
    assert _res_moved.effective_v == [0.7, 0.8] and _res_moved.mark is None
    assert "std=" not in _res_moved.text
    assert format_v_std(_res_moved) == "std=0.0500 (sampled)"

    # std_override reporting + _summarize_v_std + user-only format_v_std variants
    _rc, _rstd = _readout_coords(
        _loc, _grid[:1], _query[:1, :1, :],
        sample_v=True, std_override=0.12, generator=torch.Generator().manual_seed(1),
    )
    assert _rc.shape == (1, 4) and abs(float(_rstd[0, 0].item()) - 0.12) < 1e-6
    _act_std, _rng_std = _summarize_v_std([
        {"v_std": 0.04, "mark_close": False, "move_close": False},
        {"v_std": 0.09, "mark_close": True, "move_close": False},
        {"v_std": 0.02, "mark_close": False, "move_close": True},
    ])
    assert _act_std == 0.09 and _rng_std == (0.02, 0.09)
    _res_vary = GenerateResult(
        text="Done", n_tokens=3, n_s1_steps=0, log_path="x",
        moved=False, ended=False, v=None, move=None,
        sampled_v=True, v_std=0.09, v_std_range=(0.02, 0.09),
    )
    assert format_v_std(_res_vary) == "std=0.0200..0.0900, action=0.0900 (sampled)"
    _res_det = GenerateResult(
        text="Done", n_tokens=1, n_s1_steps=0, log_path="x",
        moved=False, ended=False, v=None, move=None,
        sampled_v=False, v_std=0.05, v_std_range=(0.05, 0.05),
    )
    assert format_v_std(_res_det) == "std=off (deterministic; head=0.0500)"
    _res_ovr = GenerateResult(
        text="Done", n_tokens=1, n_s1_steps=0, log_path="x",
        moved=False, ended=False, v=None, move=None,
        sampled_v=True, v_std=0.12, v_std_range=(0.12, 0.12), v_std_override=0.12,
    )
    assert format_v_std(_res_ovr) == "std=0.1200 (override=0.1200)"
    assert "sample_v=False" in (_root / "neural_net" / "s2_weekend_eval.py").read_text()
    assert "sample_v=False" in (_root / "neural_net" / "s2_weekend_train.py").read_text()
    _play_src = (_root / "notebooks" / "play.ipynb").read_text()
    assert "session.render_frame()" in _play_src
    assert "format_v_std" in _play_src
    assert "fs-wall-switch" in _play_src
    assert "num_extra_walls=1 if state" in _play_src
    _ts2_src = (_root / "notebooks" / "testing_s2.ipynb").read_text()
    assert "format_v_std" in _ts2_src

    # Internal wall option on new_multi_gold_game + rotated interior walls in boundary_openings
    _gw_sealed = new_multi_gold_game(
        n_gold=1, opening="forbid", num_extra_walls=1,
    )
    assert len(_gw_sealed.settings.walls) == 5, len(_gw_sealed.settings.walls)
    assert settings_to_dict(_gw_sealed.settings)["openings"] == []
    for _ in range(15):
        _gw_open = new_multi_gold_game(
            n_gold=1, opening="require", num_extra_walls=1,
        )
        assert len(_gw_open.settings.walls) == 6, len(_gw_open.settings.walls)
        _gw_dict = settings_to_dict(_gw_open.settings)
        assert _gw_dict["openings"]
        _gw_rec = reconcile_walls_to_openings(
            _gw_dict["walls"], _gw_dict["openings"],
        )
        assert len(_gw_rec) == len(_gw_dict["walls"])

    # ---- Family H (mark_wall): visibility, blocked board, Localizer-only PPO, mix
    from neural_net.mark_wall import (
        DEFAULT_MARK_BATCH_SIZE,
        DEFAULT_MARK_K,
        DEFAULT_MARK_PPO_EPOCHS,
        DEFAULT_MARK_WINNER_CE_WEIGHT,
        MARK_WALL_USER,
        compute_step_mix,
        gaussian_kl_isotropic,
        has_valid_waypoint,
        mark_wall_ppo_step,
        new_blocked_wall_game,
        segment_clear,
        segment_clear_of_wall,
        waypoint_reward,
    )
    from neural_net.s2_families import default_mix, parse_mix

    assert DEFAULT_MARK_K == 64
    assert DEFAULT_MARK_BATCH_SIZE == 8
    assert DEFAULT_MARK_PPO_EPOCHS == 1
    assert DEFAULT_MARK_WINNER_CE_WEIGHT == 0.5

    assert MARK_WALL_USER == (
        "Since you can't reach the gold directly, try to use the [MARK] tool "
        "to pick an intermediate spot (from which you can reach the gold later). "
        "Do nothing else."
    )
    # Axis-aligned wall blocking (0.2, 0.5) -> (0.8, 0.5); waypoint (0.5, 0.85) goes around
    _bar = [0.45, 0.20, 0.10, 0.50, 0.0]
    assert not segment_clear_of_wall((0.2, 0.5), (0.8, 0.5), _bar)
    assert segment_clear_of_wall((0.2, 0.5), (0.5, 0.85), _bar)
    assert segment_clear_of_wall((0.5, 0.85), (0.8, 0.5), _bar)
    assert waypoint_reward((0.5, 0.85), (0.2, 0.5), (0.8, 0.5), [_bar]) == 1.0
    assert waypoint_reward((0.5, 0.5), (0.2, 0.5), (0.8, 0.5), [_bar]) == 0.0
    assert waypoint_reward((-0.1, 0.85), (0.2, 0.5), (0.8, 0.5), [_bar]) == 0.0
    # Rotated 90-degree horizontal wall centered across y ~ 0.5
    _rot_bar = [0.75, 0.45, 0.10, 0.50, _math.pi / 2.0]
    assert not segment_clear_of_wall((0.5, 0.2), (0.5, 0.8), _rot_bar)
    assert segment_clear_of_wall((0.5, 0.2), (0.15, 0.5), _rot_bar)
    assert waypoint_reward((0.15, 0.5), (0.5, 0.2), (0.5, 0.8), [_rot_bar]) == 1.0

    # 20 blocked sealed 1-gold boards
    _mw_rng = random.Random(20261204)
    for _ in range(20):
        _bg = new_blocked_wall_game(game_size=128, rng=_mw_rng)
        _bs = _bg.settings
        assert len(_bs.gold) == 1
        assert len(_bs.walls) == 5
        assert settings_to_dict(_bs)["openings"] == []
        _ba = (float(_bs.agent_x), float(_bs.agent_y))
        _bgold = (float(_bs.gold[0][0]), float(_bs.gold[0][1]))
        assert not segment_clear(_ba, _bgold, _bs.walls)
        assert has_valid_waypoint(_ba, _bgold, _bs.walls)

    # Localizer-only PPO/GRPO: all-0 widens sigma, mixed pulls mu, s improves, 0 trunk grad
    _kl0 = gaussian_kl_isotropic(
        torch.tensor([0.5, 0.5]), torch.tensor([0.05]),
        torch.tensor([0.5, 0.5]), torch.tensor([0.05]),
    )
    assert abs(float(_kl0.item())) < 1e-6
    _mw_loc = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    _mw_body = [p for n, p in _mw_loc.named_parameters() if not n.startswith("v_std_head.")]
    _mw_std = [p for n, p in _mw_loc.named_parameters() if n.startswith("v_std_head.")]
    _mw_opt = torch.optim.AdamW([
        {"params": _mw_body, "lr": 1e-3, "weight_decay": 0.01},
        {"params": _mw_std, "lr": 5e-3, "weight_decay": 0.0},
    ])
    _dummy_lora = torch.nn.Parameter(torch.randn(4, 4))
    _mw_grid = torch.randn(1, GRID_CELLS, 16)
    _mw_q = torch.randn(1, 1, 16)
    _mw_s_true = torch.tensor([0.2, 0.8])
    with torch.no_grad():
        _c0, _, _sig0 = _mw_loc.forward_dist(_mw_grid, _mw_q)
        _mu0 = _c0[0, 0, 2:4].clone()
        _s0_val = float(_sig0[0, 0, 0].item())
        _v_zero = _mu0.unsqueeze(0) + _sig0[0, 0].unsqueeze(0) * torch.randn(16, 2)
        _lp0 = v_log_prob(_v_zero, _mu0.expand(16, 2), _sig0[0, 0].expand(16, 1))
    _out_zero = mark_wall_ppo_step(
        _mw_loc, _mw_opt, _mw_body + _mw_std,
        grid=_mw_grid, mark_query=_mw_q, s_true=_mw_s_true,
        rewards=torch.zeros(16), v_raw=_v_zero, mu_old=_mu0,
        sigma_old=_sig0[0, 0], old_log_prob=_lp0,
        ppo_epochs=2, frozen_params=[_dummy_lora],
    )
    assert _out_zero["sigma_after"] > _s0_val, (_out_zero["sigma_after"], _s0_val)
    assert _dummy_lora.grad is None

    # Mixed rewards: hits near mu + (0.1, 0.1), misses near mu - (0.1, 0.1)
    with torch.no_grad():
        _c1, _, _sig1 = _mw_loc.forward_dist(_mw_grid, _mw_q)
        _mu1 = _c1[0, 0, 2:4].clone()
        _v_pos = _mu1.unsqueeze(0) + torch.tensor([[0.08, 0.08]]).expand(8, 2)
        _v_neg = _mu1.unsqueeze(0) - torch.tensor([[0.08, 0.08]]).expand(8, 2)
        _v_mix = torch.cat((_v_pos, _v_neg), dim=0)
        _r_mix = torch.cat((torch.ones(8), torch.zeros(8)), dim=0)
        _lp1 = v_log_prob(_v_mix, _mu1.expand(16, 2), _sig1[0, 0].expand(16, 1))
    _out_mix = mark_wall_ppo_step(
        _mw_loc, _mw_opt, _mw_body + _mw_std,
        grid=_mw_grid, mark_query=_mw_q, s_true=_mw_s_true,
        rewards=_r_mix, v_raw=_v_mix, mu_old=_mu1,
        sigma_old=_sig1[0, 0], old_log_prob=_lp1,
        ppo_epochs=2, frozen_params=[_dummy_lora],
    )
    assert _out_mix["mu_after"][0] > float(_mu1[0].item())
    assert _out_mix["mu_after"][1] > float(_mu1[1].item())
    assert _dummy_lora.grad is None

    # Batched M=4, K=64 step: shapes, detached sigma from pg_loss, two-sided pull-back,
    # all-1 tightening, and OOB domain penalty
    _mw_loc_b = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    _mw_b_body = [p for n, p in _mw_loc_b.named_parameters() if not n.startswith("v_std_head.")]
    _mw_b_std = [p for n, p in _mw_loc_b.named_parameters() if n.startswith("v_std_head.")]
    _mw_b_opt = torch.optim.AdamW([
        {"params": _mw_b_body, "lr": 1e-3, "weight_decay": 0.01},
        {"params": _mw_b_std, "lr": 5e-3, "weight_decay": 0.0},
    ])
    _bg_grid = torch.randn(4, GRID_CELLS, 16)
    _bg_q = torch.randn(4, 1, 16)
    _bg_s = torch.tensor([[0.2, 0.8], [0.8, 0.2], [0.3, 0.3], [0.7, 0.7]])

    # 1) pg_loss alone does not move v_std_head (sigma detached inside v_log_prob)
    with torch.no_grad():
        _bc0, _, _bsig0 = _mw_loc_b.forward_dist(_bg_grid, _bg_q)
        _bmu0 = _bc0[:, 0, 2:4].clone()
        _bs0 = _bsig0[:, 0, :].clone()
        _bv0 = _bmu0.unsqueeze(1) + torch.randn(4, 64, 2) * _bs0.unsqueeze(1)
        _blp0 = v_log_prob(_bv0, _bmu0.unsqueeze(1).expand(4, 64, 2), _bs0.unsqueeze(1).expand(4, 64, 1))
        _br0 = torch.cat((torch.ones(4, 16), torch.zeros(4, 48)), dim=1)
        _std_w_before = [p.detach().clone() for p in _mw_b_std]
    _out_pg_only = mark_wall_ppo_step(
        _mw_loc_b, _mw_b_opt, _mw_b_body + _mw_b_std,
        grid=_bg_grid, mark_query=_bg_q, s_true=_bg_s,
        rewards=_br0, v_raw=_bv0, mu_old=_bmu0, sigma_old=_bs0, old_log_prob=_blp0,
        ppo_epochs=1, explore_beta=0.0, tight_gamma=0.0, s_weight=0.0, oob_weight=0.0,
        frozen_params=[_dummy_lora],
    )
    assert _out_pg_only["batch_size"] == 4
    assert len(_out_pg_only["sigma_after_list"]) == 4
    assert len(_out_pg_only["mu_after_list"]) == 4
    for _p_old, _p_new in zip(_std_w_before, _mw_b_std):
        assert torch.equal(_p_old, _p_new.detach()), "pg_loss leaked grad into v_std_head"

    # 2) Two-sided L_sigma pulls sigma DOWN toward sigma_explore when above 0.20 on all-0
    with torch.no_grad():
        _mw_loc_b.v_std_head[-1].weight.zero_()
        _mw_loc_b.v_std_head[-1].bias.fill_(3.5)
        _bc1, _, _bsig1 = _mw_loc_b.forward_dist(_bg_grid, _bg_q)
        _bmu1 = _bc1[:, 0, 2:4].clone()
        _bs1 = _bsig1[:, 0, :].clone()
        _sig_hi = float(_bs1.mean().item())
        assert _sig_hi > 0.21, _sig_hi
        _bv1 = _bmu1.unsqueeze(1) + torch.randn(4, 64, 2) * _bs1.unsqueeze(1)
        _blp1 = v_log_prob(_bv1, _bmu1.unsqueeze(1).expand(4, 64, 2), _bs1.unsqueeze(1).expand(4, 64, 1))
    _out_pullback = mark_wall_ppo_step(
        _mw_loc_b, _mw_b_opt, _mw_b_body + _mw_b_std,
        grid=_bg_grid, mark_query=_bg_q, s_true=_bg_s,
        rewards=torch.zeros(4, 64), v_raw=_bv1, mu_old=_bmu1, sigma_old=_bs1, old_log_prob=_blp1,
        ppo_epochs=1, sigma_explore=0.20, frozen_params=[_dummy_lora],
    )
    assert _out_pullback["sigma_after"] < _sig_hi, (_out_pullback["sigma_after"], _sig_hi)

    # 3) All-1 batch tightens sigma toward sigma_tight
    with torch.no_grad():
        _bc2, _, _bsig2 = _mw_loc_b.forward_dist(_bg_grid, _bg_q)
        _bmu2 = _bc2[:, 0, 2:4].clone()
        _bs2 = _bsig2[:, 0, :].clone()
        _sig_pre_tight = float(_bs2.mean().item())
        _bv2 = _bmu2.unsqueeze(1) + torch.randn(4, 64, 2) * _bs2.unsqueeze(1)
        _blp2 = v_log_prob(_bv2, _bmu2.unsqueeze(1).expand(4, 64, 2), _bs2.unsqueeze(1).expand(4, 64, 1))
    _out_tight = mark_wall_ppo_step(
        _mw_loc_b, _mw_b_opt, _mw_b_body + _mw_b_std,
        grid=_bg_grid, mark_query=_bg_q, s_true=_bg_s,
        rewards=torch.ones(4, 64), v_raw=_bv2, mu_old=_bmu2, sigma_old=_bs2, old_log_prob=_blp2,
        ppo_epochs=1, frozen_params=[_dummy_lora],
    )
    assert _out_tight["sigma_after"] < _sig_pre_tight

    # 4) OOB penalty pulls mu back toward [0, 1]^2 when mu exceeds [0, 1]
    _oob_loc = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    with torch.no_grad():
        for _p in _oob_loc.parameters():
            _p.zero_()
        # Make refine an identity residual and attend head 1 to top-right cell (0.96875, 0.96875)
        _oob_loc.in_proj.weight[0, 16] = 10.0
        _oob_loc.in_proj.weight[0, 17] = 10.0
        _oob_loc.q_proj.bias[8] = 10.0
        _oob_loc.offset[1].bias.fill_(0.5)
        _bc3, _, _bsig3 = _oob_loc.forward_dist(_bg_grid, _bg_q)
        _bmu3 = _bc3[:, 0, 2:4].clone()
        _bs3 = _bsig3[:, 0, :].clone()
        assert float(_bmu3.min()) > 1.05, float(_bmu3.min())
        _bv3 = _bmu3.unsqueeze(1) + torch.randn(4, 64, 2) * _bs3.unsqueeze(1)
        _blp3 = v_log_prob(_bv3, _bmu3.unsqueeze(1).expand(4, 64, 2), _bs3.unsqueeze(1).expand(4, 64, 1))
    _oob_params = list(_oob_loc.parameters())
    _oob_opt = torch.optim.AdamW(_oob_params, lr=1e-2)
    _out_oob = mark_wall_ppo_step(
        _oob_loc, _oob_opt, _oob_params,
        grid=_bg_grid, mark_query=_bg_q, s_true=_bg_s,
        rewards=torch.zeros(4, 64), v_raw=_bv3, mu_old=_bmu3, sigma_old=_bs3, old_log_prob=_blp3,
        ppo_epochs=1, explore_beta=0.0, tight_gamma=0.0, s_weight=0.0, oob_weight=1.0,
        frozen_params=[_dummy_lora],
    )
    assert _out_oob["oob_loss"] > 0.0
    _mu3_after_mean = sum(x + y for x, y in _out_oob["mu_after_list"]) / 8.0
    assert _mu3_after_mean < float(_bmu3.mean().item())

    # 5) Pure-RL winner_cell_ce breaks a saturated softmax lock on distant cells
    # without touching v_std_head
    _wce_loc = Localizer(
        hidden_size=16, dim=8, refine_layers=1, heads=2, mlp_dim=16,
        v_std_hidden_dim=12,
    )
    with torch.no_grad():
        for _p in _wce_loc.parameters():
            _p.zero_()
        # Lock head 1 onto top-right cell 15 (x=0.96875, y=0.96875) with saturated softmax
        _wce_loc.in_proj.weight[0, 16] = 20.0
        _wce_loc.in_proj.weight[0, 17] = 20.0
        _wce_loc.q_proj.bias[8] = 20.0
        _wc0, _wlog0, _wsig0 = _wce_loc.forward_dist(_bg_grid, _bg_q)
        _wmu0 = _wc0[:, 0, 2:4].clone()
        _ws0 = _wsig0[:, 0, :].clone()
        # Winners land in bottom-left cell (0.05, 0.05) -> cell index 15*16 + 0 = 240
        _w_win_pt = torch.tensor([0.05, 0.05]).view(1, 1, 2).expand(4, 16, 2)
        _w_los_pt = torch.tensor([0.95, 0.95]).view(1, 1, 2).expand(4, 48, 2)
        _wv = torch.cat((_w_win_pt, _w_los_pt), dim=1)
        _wr = torch.cat((torch.ones(4, 16), torch.zeros(4, 48)), dim=1)
        _wlp = v_log_prob(_wv, _wmu0.unsqueeze(1).expand(4, 64, 2), _ws0.unsqueeze(1).expand(4, 64, 1))
        _target_cell = 240
        _logp_before = float(
            torch.nn.functional.log_softmax(_wlog0[:, 0, 1, :], dim=-1)[:, _target_cell].mean().item()
        )
        _wce_std_before = [
            p.detach().clone() for n, p in _wce_loc.named_parameters() if n.startswith("v_std_head.")
        ]
    _wce_params = list(_wce_loc.parameters())
    _wce_opt = torch.optim.AdamW(_wce_params, lr=5e-2)
    _out_wce = mark_wall_ppo_step(
        _wce_loc, _wce_opt, _wce_params,
        grid=_bg_grid, mark_query=_bg_q, s_true=_bg_s,
        rewards=_wr, v_raw=_wv, mu_old=_wmu0, sigma_old=_ws0, old_log_prob=_wlp,
        ppo_epochs=1, explore_beta=0.0, tight_gamma=0.0, s_weight=0.0,
        oob_weight=0.0, winner_ce_weight=0.5, frozen_params=[_dummy_lora],
    )
    assert _out_wce["winner_ce_loss"] > 0.0
    with torch.no_grad():
        _, _wlog1, _ = _wce_loc.forward_dist(_bg_grid, _bg_q)
        _logp_after = float(
            torch.nn.functional.log_softmax(_wlog1[:, 0, 1, :], dim=-1)[:, _target_cell].mean().item()
        )
    assert _logp_after > _logp_before, (_logp_before, _logp_after)
    for _p0, (_, _p1) in zip(
        _wce_std_before,
        [(n, p) for n, p in _wce_loc.named_parameters() if n.startswith("v_std_head.")],
    ):
        assert torch.equal(_p0, _p1.detach()), "winner_ce_loss leaked grad into v_std_head"

    # Family weights: G=0, H=0.80, A..F proportional; step_mix preserves exact board share
    _dm = default_mix()
    assert _dm["G"] == 0.0 and _dm["H"] == 0.80
    assert abs(sum(_dm.values()) - 1.0) < 1e-9
    assert _dm["A"] == 0.04 and _dm["B"] == 0.04 and _dm["C"] == 0.04
    assert _dm["D"] == 0.03 and _dm["E"] == 0.03 and _dm["F"] == 0.02
    _sm = compute_step_mix(_dm, 8)
    _exp_h = _sm["H"] * 8.0
    _exp_other = sum(v for k, v in _sm.items() if k != "H")
    assert abs(_exp_h / (_exp_h + _exp_other) - 0.80) < 1e-9
    _pm = parse_mix(None)
    assert "G" not in _pm and abs(_pm["H"] - 0.80) < 1e-9
    _pm_sub = parse_mix("H=0.7,C=0.3,A=0,B=0,D=0,E=0,F=0")
    assert set(_pm_sub) == {"C", "H"} and abs(_pm_sub["H"] - 0.7) < 1e-9
    _sm_sub = compute_step_mix(_pm_sub, 8)
    _exp_h_sub = _sm_sub["H"] * 8.0
    assert abs(_exp_h_sub / (_exp_h_sub + _sm_sub["C"]) - 0.7) < 1e-9
    _wt_src = (_root / "neural_net" / "s2_weekend_train.py").read_text()
    assert "adapter_dir=gemma" in _wt_src
    checks += 1

    return (
        f"{checks} unit groups passed (ratings, rewards, noise, tripwire, "
        "source, batching, scrambler, questions, stack-eq, vram-split, "
        "persist-stamp, resume-unfinished, weekend-ckpt, "
        "multi-gold datagen flag, openings, end-game parse, prompt "
        "composition, openings backfill, leak scrubber, core-tip seed, "
        "step estimate, cosine floor, nams retrieval off, "
        "openings reconcile, lcb v6 compare, sports-learning mark, "
        "family H mark-wall RL)"
    )


def t2_data() -> str:
    """Materialized external data vs the manifest -- run AFTER
    ``python -m training.download_external`` (setup_env.sh does it)."""
    from training.external_data import load_manifest, sources_from_manifest

    entries = [e for e in load_manifest() if e.enabled]
    assert entries, "manifest has no enabled entries"
    parts = []
    for entry in entries:
        meta_path = entry.data_dir / "meta.json"
        assert meta_path.is_file(), (
            f"{entry.name}: not materialized -- run python -m "
            "training.download_external"
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data_path = entry.data_dir / "data.jsonl"
        n_lines = sum(
            1 for line in open(data_path, encoding="utf-8") if line.strip()
        )
        assert n_lines == int(meta["examples"]), (
            f"{entry.name}: data.jsonl has {n_lines} rows but meta.json "
            f"says {meta['examples']}"
        )
        if entry.probe:
            assert entry.probe_path.is_file(), (
                f"{entry.name}: probe file missing: {entry.probe_path}"
            )
        parts.append(f"{entry.name}={n_lines}")
    sources = sources_from_manifest()
    assert all(s.weight > 0 for s in sources)
    return f"{len(entries)} source(s) verified: " + ", ".join(parts)


def t3_model() -> str:
    """4-bit QLoRA load + one collated forward/backward per loss kind
    (image example included) + teacher-path sanity. GPU required."""
    import torch

    from agent.config import CONFIG
    from agent.model import ADAPTERS, spec_for
    from training.train import (
        Collator,
        JsonlSource,
        TrainConfig,
        build_model,
        resolve_terminator_id,
        weighted_loss,
    )

    cfg = TrainConfig(label="selftest_t3")
    spec = spec_for(cfg.architecture or CONFIG.model_key)
    model, processor, lora_targets, projector = build_model(
        spec, cfg, CONFIG.hf_token
    )
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        terminator = resolve_terminator_id(model, tokenizer)
        collator = Collator(processor, ADAPTERS[spec.family], terminator,
                            compute_dtype=torch.bfloat16, device=cfg.device)

        # Keep the temp dir alive for the WHOLE stage: image examples hold
        # absolute paths into it, and the processor hard-fails (misleading
        # "Incorrect padding" / base64 error) if the file is already gone.
        with tempfile.TemporaryDirectory(prefix="selftest_t3_") as tmp:
            smoke = _write_smoke_jsonl(Path(tmp))
            exs = list(JsonlSource(smoke).examples())
            by_kind = {
                "ce_text": next(e for e in exs
                                if e.loss == "ce" and not e.declares_image()
                                and not e.span_weights),
                "ce_image": next(e for e in exs if e.declares_image()),
                "kd": next(e for e in exs if e.loss == "kd"),
                "neg_span": next(e for e in exs if e.span_weights),
            }
            losses = {}
            model.train()
            for kind, ex in by_kind.items():
                built = collator.build(ex)
                if kind == "ce_image":
                    assert any(
                        v.dtype.is_floating_point
                        for v in built["model_inputs"].values()
                        if isinstance(v, torch.Tensor)
                    ), "image example collated without pixel values"
                loss = weighted_loss(model, built["model_inputs"],
                                     built["weights"], loss_kind=ex.loss)
                loss.backward()
                model.zero_grad(set_to_none=True)
                lv = float(loss.detach())
                assert lv == lv and abs(lv) < 1e4, f"{kind}: bad loss {lv}"
                losses[kind] = lv

            # Teacher-path sanity: with a FRESH (identity) adapter, student ==
            # teacher, so the KD soft-CE must equal the teacher's own entropy --
            # i.e. the smallest value it can take. A mismatch means
            # disable_adapter() is not returning the base distribution.
            import torch.nn.functional as F

            from training.train import (
                _teacher_hidden,
                apply_lm_head_chunked,
            )

            ex = by_kind["kd"]
            built = collator.build(ex)
            kd_loss = float(weighted_loss(
                model, built["model_inputs"], built["weights"], loss_kind="kd"
            ).detach())
            with torch.no_grad():
                # Same gather + chunked lm_head + softcap as weighted_loss.
                wts = built["weights"]
                ids = built["model_inputs"]["input_ids"]
                seq_len = int(ids.shape[1])
                nz = wts[:, 1:] != 0
                first = int(nz.float().argmax(dim=1).min()) + 1
                tail = seq_len - first
                w = wts[:, -tail:].reshape(-1)
                mask = w != 0
                mask_idx = mask.nonzero(as_tuple=True)[0]
                n_pos = tail
                row_of = mask_idx // n_pos
                col_of = mask_idx % n_pos
                hidden = _teacher_hidden(
                    model, built["model_inputs"], teacher="base",
                )
                gathered = hidden[:, -(tail + 1):, :][row_of, col_of]
                t = apply_lm_head_chunked(model, gathered, 1024).float()
                entropy = float(
                    (-(F.softmax(t, -1) * F.log_softmax(t, -1)).sum(-1)
                     * w[mask]).sum()
                    / w[mask].abs().sum()
                )
            assert abs(kd_loss - entropy) < 0.05, (
                f"fresh-adapter KD loss {kd_loss:.4f} != teacher entropy "
                f"{entropy:.4f} -- disable_adapter() may not bypass the adapter"
            )

            # kd_anchor fallback sanity: with NO anchor adapter loaded the
            # anchor teacher deliberately falls back to the base (epoch-1
            # semantics, train.py THREE LOSS KINDS), so kd and kd_anchor
            # must agree on the same example (bf16 tolerance only).
            kda_loss = float(weighted_loss(
                model, built["model_inputs"], built["weights"],
                loss_kind="kd_anchor",
            ).detach())
            assert abs(kda_loss - kd_loss) < 0.02, (
                f"kd_anchor without an anchor adapter gave {kda_loss:.4f} "
                f"vs kd {kd_loss:.4f} -- the base fallback is broken"
            )

            # SHAPE VS SCALE regression (2026-08-05, weighted_loss
            # docstring): an example_weight of 0.1 must scale the loss by
            # EXACTLY 0.1. The old code carried reply-wide reward on the
            # span weights, where per-example normalization cancelled it
            # -- every reward knob was a near-no-op. eval() + no_grad like
            # the t4 parity check: the two forwards must differ ONLY in
            # example_weight, never in dropout/NEFTune noise, and neither
            # needs an autograd graph.
            model.eval()
            ex = by_kind["ce_text"]
            built = collator.build(ex)
            with torch.no_grad():
                base_loss = weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind="ce", example_weight=built["example_weight"],
                )
                scaled_loss = weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind="ce",
                    example_weight=built["example_weight"] * 0.1,
                )
            assert abs(float(scaled_loss) - 0.1 * float(base_loss)) < 1e-4, (
                f"example_weight x0.1 gave {float(scaled_loss):.5f}, want "
                f"{0.1 * float(base_loss):.5f} -- the scale is being "
                "normalized away again"
            )

            # Bounded unlikelihood (weighted_loss NEGATIVE WEIGHTS): the
            # smoke set's negative-span example must produce a FINITE,
            # NON-NEGATIVE loss (negative-weight CE -- the 2026-08-01
            # collapse objective -- goes negative immediately), and KD
            # kinds must refuse negative weights outright.
            neg_built = collator.build(by_kind["neg_span"])
            assert float((neg_built["weights"] < 0).sum()) > 0, (
                "smoke neg_span example lost its negative weights"
            )
            with torch.no_grad():
                neg_loss = float(weighted_loss(
                    model, neg_built["model_inputs"], neg_built["weights"],
                    loss_kind="ce",
                    example_weight=neg_built["example_weight"],
                ))
            assert neg_loss == neg_loss and neg_loss >= 0.0, (
                f"unlikelihood loss {neg_loss} -- negative or NaN means "
                "the bounded -log(1-p) branch regressed to negative CE"
            )
            try:
                weighted_loss(model, neg_built["model_inputs"],
                              neg_built["weights"], loss_kind="kd")
                raise AssertionError(
                    "kd accepted negative span weights -- must ValueError"
                )
            except ValueError:
                pass

            peak = torch.cuda.max_memory_allocated() / 2**30
            return (
                f"{len(lora_targets)} LoRA targets, {len(projector)} projector "
                f"module(s), terminator {terminator}; losses "
                + ", ".join(f"{k}={v:.3f}" for k, v in losses.items())
                + f"; KD==teacher-entropy ok; kd_anchor fallback ok; "
                f"example_weight x0.1 scales exactly; unlikelihood "
                f"{neg_loss:.3f} finite/non-negative; kd rejects negatives; "
                f"peak {peak:.1f} GiB"
            )
    finally:
        _free_cuda(model)


def t4_train() -> str:
    """Micro-batch parity + CLI smoke train + forced rollback and the
    consecutive-rollback early stop."""
    import torch

    from agent.config import CONFIG
    from agent.model import ADAPTERS, spec_for
    from training.train import (
        Collator,
        JsonlSource,
        TrainConfig,
        build_model,
        epoch_batches,
        resolve_terminator_id,
        weighted_loss,
    )

    smoke_dir = REPO_ROOT / "logs" / "selftest_smoke"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True)
    smoke = _write_smoke_jsonl(smoke_dir)

    # ---- (a) batch-4 vs batch-1 loss parity on the mixed smoke set
    cfg = TrainConfig(label="selftest_t4")
    spec = spec_for(cfg.architecture or CONFIG.model_key)
    model, processor, _, _ = build_model(spec, cfg, CONFIG.hf_token)
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        terminator = resolve_terminator_id(model, tokenizer)
        collator = Collator(processor, ADAPTERS[spec.family], terminator,
                            compute_dtype=torch.bfloat16, device=cfg.device)
        exs = list(JsonlSource(smoke).examples())
        model.eval()  # dropout off -- parity must be deterministic aside
                      # from bf16/SDPA shape-dependent numerics
        solo: dict[int, float] = {}
        with torch.no_grad():
            for i, ex in enumerate(exs):
                built = collator.build(ex)
                solo[id(ex)] = float(weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind=ex.loss,
                ))
            import random as _random
            worst_rel = 0.0
            worst_abs = 0.0
            worst_desc = ""
            for batch in epoch_batches(exs, 4, _random.Random(0)):
                built = collator.build_batch(batch)
                _, per_ex = weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind=batch[0].loss, return_per_example=True,
                )
                for ex, lv in zip(batch, per_ex.tolist()):
                    ref = solo[id(ex)]
                    abs_d = abs(lv - ref)
                    rel = abs_d / max(abs(ref), 1e-6)
                    if rel > worst_rel:
                        worst_rel = rel
                        worst_abs = abs_d
                        worst_desc = (
                            f"loss={ex.loss} image={ex.declares_image()} "
                            f"solo={ref:.4f} batch={lv:.4f}"
                        )
        # bf16 + SDPA: padded vs unpadded shapes are not bit-identical.
        # Gemma 4 multimodal batches are noisier still (vision aux + longer
        # soft-token stretches). A few–ten percent is numerical; a factor
        # of 2+ is a padding/masking/image-routing bug. Accept either a
        # relative OR a small absolute gap (tiny solo losses make relative
        # error explode without a real bug).
        ok = worst_rel < 0.10 or worst_abs < 0.05
        assert ok, (
            f"batch-4 per-example loss deviates {worst_rel:.1%} "
            f"(abs {worst_abs:.4f}) from batch-1; worst: {worst_desc}"
        )
        worst = worst_rel  # for the return string below
    finally:
        _free_cuda(model)

    # ---- (b) CLI smoke train: mixed sources, checkpoint + eval row land
    r = _run_cli([
        "training.train", "--data", str(smoke),
        "--label", "selftest_t4", "--epochs", "2",
        "--micro-batch", "2", "--grad-accum", "2",
        "--save-steps", "2", "--max-steps", "4",
        "--holdout-fraction", "0.2",
    ], timeout=5400)
    assert r.returncode == 0, (
        f"smoke train failed (rc {r.returncode}): ...{r.stderr[-800:]}"
    )
    ckpt = _newest(f"weights/{spec.key}/selftest_t4_step*")
    assert (ckpt / "adapter_model.safetensors").is_file(), f"no adapter in {ckpt}"
    run_dir = _newest("logs/train_selftest_t4_*")
    eval_rows = [
        json.loads(line)
        for line in (run_dir / "eval_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert eval_rows and any("heldout_loss" in row for row in eval_rows), (
        "no heldout_loss eval row in eval_log.jsonl"
    )

    # ---- (c) forced rollback + consecutive-rollback stop: a destructive
    # LR regresses the holdout fast. --hard-multiplier 1.0 makes ANY
    # worse-than-best eval a HARD regression, so a rollback fires at the
    # first bad eval and the SECOND consecutive one must end the run
    # early (2026-08-05 aug4 fix: rollback/re-regress loops burned both
    # epochs) -- with exit 0 and a done event standing behind
    # last_good_checkpoint, which is the orchestrator's hand-off contract.
    r2 = _run_cli([
        "training.train", "--data", str(smoke),
        "--label", "selftest_t4rb", "--epochs", "8",
        "--lr", "0.05", "--micro-batch", "2", "--grad-accum", "1",
        "--save-steps", "2", "--max-steps", "10",
        "--holdout-fraction", "0.2", "--regression-tolerance", "0",
        "--hard-multiplier", "1.0",
        "--on-regression", "rollback", "--max-rollbacks", "0",
    ], timeout=5400)
    assert r2.returncode == 0, (
        f"rollback run crashed (rc {r2.returncode}): ...{r2.stderr[-800:]}"
    )
    rb_dir = _newest("logs/train_selftest_t4rb_*")
    events = [
        json.loads(line)
        for line in (rb_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rolled = [e for e in events if e["kind"] == "rolled_back"]
    assert rolled, (
        "no rolled_back event despite lr=0.05 + tolerance 0 -- rollback "
        "path untested (rerun; if it persists, inspect events.jsonl: "
        f"{rb_dir})"
    )
    stops = [e for e in events if e["kind"] == "consecutive_rollback_stop"]
    dones = [e for e in events if e["kind"] == "done"]
    assert dones, f"no done event in {rb_dir} -- hand-off contract broken"
    assert dones[-1].get("last_good_checkpoint") not in (None, "", "None"), (
        f"done event has no last_good_checkpoint: {dones[-1]}"
    )
    assert stops, (
        "no consecutive_rollback_stop despite a destructive LR and "
        "hard-multiplier 1.0 -- either the run improved on consecutive "
        "evals (rerun; unlikely at lr=0.05) or the early-stop path is "
        f"broken (events.jsonl: {rb_dir})"
    )
    assert dones[-1].get("ended_early"), (
        f"stop fired but done event lacks ended_early: {dones[-1]}"
    )
    return (
        f"parity worst dev {worst:.2%}; smoke ckpt {ckpt.name} + "
        f"{len(eval_rows)} eval row(s); rollback fired {len(rolled)}x, "
        f"consecutive-rollback stop ended the run early"
    )


def t5_datagen() -> str:
    """Tiny parallel datagen run. GPU + NAMS required."""
    label = "selftest_t5"
    out_dir = REPO_ROOT / "data_game" / label
    if out_dir.exists():
        shutil.rmtree(out_dir)
    r = _run_cli([
        "training.generate_game_traces", "--label", label,
        "--games", "2", "--max-moves", "5", "--parallel", "2",
        "--seed", "7",
    ], timeout=7200)
    assert r.returncode == 0, (
        f"datagen failed (rc {r.returncode}) -- tripwire or crash: "
        f"...{r.stderr[-800:]}"
    )
    traces = out_dir / "traces.jsonl"
    records = [
        json.loads(line)
        for line in traces.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records, "no trace records written"
    for rec in records:
        assert rec["messages"] and rec["target_text"] is not None
        urls = [
            part["url"]
            for m in rec["messages"]
            for part in (m.get("content") or [])
            if isinstance(part, dict) and part.get("type") == "image"
        ]
        assert urls, "record without an image part"
        for u in urls:
            assert (out_dir / u).is_file(), f"referenced frame missing: {u}"
    stats = json.loads((out_dir / "generation_stats.json").read_text())
    assert stats["games"] == 2, stats
    assert stats["generations"] == len(records), (
        f'{stats["generations"]} generations vs {len(records)} records'
    )
    n_images = len(list((out_dir / "images").glob("*.png")))
    assert n_images == len(records), (
        f"{n_images} stored frames vs {len(records)} records"
    )
    rated = sum(1 for rec in records if rec["meta"].get("rating") is not None)

    # Analyst KD-anchor file: one record per round minus the (counted)
    # truncated-search skips, same stable frames, analyses nonempty.
    analyst_path = out_dir / "analyst_traces.jsonl"
    assert analyst_path.is_file(), "no analyst_traces.jsonl written"
    analyst_records = [
        json.loads(line)
        for line in analyst_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n_expected = len(records) - stats.get("analyst_skipped_search", 0)
    assert len(analyst_records) == n_expected, (
        f"{len(analyst_records)} analyst records vs {n_expected} expected "
        f"({len(records)} rounds - "
        f"{stats.get('analyst_skipped_search', 0)} skipped)"
    )
    assert stats.get("analyst_records", 0) == len(analyst_records), stats
    for rec in analyst_records:
        assert rec["target_text"], "analyst record with empty analysis"
        urls = [
            part["url"]
            for m in rec["messages"]
            for part in (m.get("content") or [])
            if isinstance(part, dict) and part.get("type") == "image"
        ]
        assert urls, "analyst record without an image part"
        for u in urls:
            assert (out_dir / u).is_file(), f"analyst frame missing: {u}"

    plots = _newest(f"logs/datagen_stats_{label}_*")
    assert (plots / "summary.png").is_file(), f"no summary.png under {plots}"
    return (
        f"{len(records)} records / {stats['games']} games, {rated} rated, "
        f"{len(analyst_records)} analyst records, {n_images} frames, "
        f"plots at {plots.name}"
    )


def t6_ab() -> str:
    """Batched vs solo generation A/B.

      (1) identical prompts x3 -- true GPU batch (no pad); must match solo.
      (2) variable-length prompts. The longest row's length is 1 mod 32,
          so the padded total is the historical SDPA residue width, and
          that row's own length is the same residue. ``generate_batch``
          must left-pad those prompts with no filler nudge and match
          each row's solo greedy reply. Run with ``GS_PAD_PARITY=1`` so
          the prefill logits are compared too.
    """
    import logging as _logging

    from agent.model import get_model, stack_equal_length

    residue_mod = 32
    residue = 1
    model = get_model()
    with tempfile.TemporaryDirectory(prefix="selftest_t6_") as tmp:
        img = _tiny_png(Path(tmp) / "board.png", seed=9)
        q_same = "In one short sentence, what colors do you see?"
        same_prompts = [
            [{"role": "user", "content": [
                {"type": "image", "url": str(img)},
                {"type": "text", "text": q_same},
            ]}]
            for _ in range(3)
        ]
        same_enc = [model.encode_messages(p) for p in same_prompts]
        same_lens = {int(e["input_ids"].shape[1]) for e in same_enc}
        assert len(same_lens) == 1, same_lens
        stacked = stack_equal_length(same_enc)
        assert stacked["input_ids"].shape[0] == 3

        # Repeated " again" moves the token length. Pick a length that is
        # 1 mod 32 as the LONGEST row (padded total ≡ 1, and that row's
        # own length ≡ 1) plus two shorter distinct lengths.
        base_q = ("Answer briefly: is the grid mostly empty? Explain in "
                  "one sentence why you think so.")

        def _var_prompt(text: str) -> list[dict]:
            return [{"role": "user", "content": [
                {"type": "image", "url": str(img)},
                {"type": "text", "text": text},
            ]}]

        len_to_text: dict[int, str] = {}
        var_lens: list[int] = []
        for k in range(128):
            text = base_q + " again" * k
            n = int(
                model.encode_messages(_var_prompt(text))["input_ids"].shape[1]
            )
            len_to_text.setdefault(n, text)
            residues = sorted(
                length for length in len_to_text
                if length % residue_mod == residue
            )
            if not residues:
                continue
            longest = residues[-1]
            shorter = sorted(
                length for length in len_to_text if length < longest
            )
            if len(shorter) >= 2:
                var_lens = [shorter[0], shorter[len(shorter) // 2], longest]
                break
        assert len(var_lens) == 3, (
            f"could not build a 1-mod-32 padded width plus two shorter "
            f"rows from the filler scan: {sorted(len_to_text)}"
        )
        assert max(var_lens) % residue_mod == residue, var_lens
        assert any(n % residue_mod == residue for n in var_lens)
        var_prompts = [_var_prompt(len_to_text[n]) for n in var_lens]

        original = model._sampling_kwargs
        model._sampling_kwargs = lambda: {"do_sample": False}
        try:
            solo_same = [
                model.generate(p, max_new_tokens=48) for p in same_prompts
            ]
            batched_same = model.generate_batch(
                [{"messages": p} for p in same_prompts], max_new_tokens=48,
            )
            solo_var = [
                model.generate(p, max_new_tokens=48) for p in var_prompts
            ]

            class _Capture(_logging.Handler):
                def __init__(self) -> None:
                    super().__init__()
                    self.lines: list[str] = []

                def emit(self, record: _logging.LogRecord) -> None:
                    self.lines.append(record.getMessage())

            cap = _Capture()
            _logging.getLogger("agent.model").addHandler(cap)
            try:
                batched_var = model.generate_batch(
                    [{"messages": p} for p in var_prompts],
                    max_new_tokens=48,
                )
            finally:
                _logging.getLogger("agent.model").removeHandler(cap)
        finally:
            model._sampling_kwargs = original

    padded_engaged = any(
        ("padded batch" in line or "prefix-kv batch" in line)
        for line in cap.lines
    )
    assert padded_engaged, (
        "variable-length batch did NOT take the padded / prefix-kv path "
        "-- it fell back to length cohorts, which kills parallel-datagen "
        "throughput. generate_batch log: " + " | ".join(cap.lines)
    )
    assert not any("POISON MODE 2 RESCUE" in line for line in cap.lines), (
        "generate_batch nudged a 1-mod-32 row; that dodge is gone. "
        "generate_batch log: " + " | ".join(cap.lines)
    )

    mism_same = [
        (i, s, b) for i, (s, b) in enumerate(zip(solo_same, batched_same))
        if s != b
    ]
    mism_var = [
        (i, s, b) for i, (s, b) in enumerate(zip(solo_var, batched_var))
        if s != b
    ]
    assert not mism_same, (
        "equal-length true batch != solo: "
        + "; ".join(
            f"[{i}] solo={s!r} batched={b!r}" for i, s, b in mism_same
        )
    )
    assert not mism_var, (
        "variable-length padded / prefix-kv batch != solo at a "
        "1-mod-32 width: "
        + "; ".join(
            f"[{i}] solo={s!r} batched={b!r}" for i, s, b in mism_var
        )
    )

    # Shared system dump so prefix-KV can engage (B). Same image, two
    # distinct user lengths. Own tempdir: the earlier t6 with-block is gone.
    with tempfile.TemporaryDirectory(prefix="selftest_t6pk_") as tmp2:
        img2 = _tiny_png(Path(tmp2) / "board.png", seed=9)
        pk_q = ("Answer briefly: is the grid mostly empty? Explain in "
                "one sentence why you think so.")
        sys = {"role": "system", "content": [{"type": "text", "text":
               "You are the scene player. Reply in one short sentence."}]}
        pk_prompts = [
            [sys, {"role": "user", "content": [
                {"type": "image", "url": str(img2)},
                {"type": "text", "text": pk_q + " again" * k},
            ]}]
            for k in (0, 12)
        ]
        original = model._sampling_kwargs
        model._sampling_kwargs = lambda: {"do_sample": False}
        try:
            solo_pk = [model.generate(p, max_new_tokens=48) for p in pk_prompts]
            cap2 = _Capture()
            _logging.getLogger("agent.model").addHandler(cap2)
            try:
                batched_pk = model.generate_batch(
                    [{"messages": p} for p in pk_prompts], max_new_tokens=48,
                )
            finally:
                _logging.getLogger("agent.model").removeHandler(cap2)
        finally:
            model._sampling_kwargs = original
    pk_engaged = any("prefix-kv batch" in line for line in cap2.lines)
    # If the chat template does not keep system tokens as a prefix of
    # the full encode, B correctly skips. That is a skip, not a silent
    # left-pad-while-claiming-B.
    if pk_engaged:
        mism_pk = [
            (i, s, b) for i, (s, b) in enumerate(zip(solo_pk, batched_pk))
            if s != b
        ]
        assert not mism_pk, (
            "prefix-kv batch != solo: "
            + "; ".join(f"[{i}] solo={s!r} batched={b!r}"
                        for i, s, b in mism_pk)
        )
        pk_note = "prefix-kv engaged"
    else:
        pk_note = (
            "prefix-kv skipped (system tokens not a template prefix; "
            "leftover path used): " + " | ".join(cap2.lines[-4:])
        )

    return (
        f"equal-len 3/3 identical (true batch); var-len "
        f"{len(var_prompts)}/{len(var_prompts)} identical at widths "
        f"{var_lens} (max % 32 == 1, no nudge); {pk_note}; "
        f"e.g. same0={solo_same[0][:50]!r}"
    )


def t7_e2e() -> str:
    """t5's traces through real train steps: GameTraceSource (weighted CE)
    plus PlayerAnchorSource (kd_anchor; no anchor checkpoint -> base
    teacher, epoch-1 semantics) plus AnalystTraceSource (KD vs the frozen
    base), mixed buckets."""
    from training.game_traces import (
        AnalystTraceSource,
        GameTraceSource,
        PlayerAnchorSource,
    )
    from training.train import TrainConfig, run_training

    traces = REPO_ROOT / "data_game" / "selftest_t5" / "traces.jsonl"
    assert traces.is_file(), "run t5 first (its output is this stage's input)"
    src = GameTraceSource(traces, noise_seed=1)
    psrc = PlayerAnchorSource(traces, weight=1.0, noise_seed=1)
    asrc = AnalystTraceSource(
        traces.parent / "analyst_traces.jsonl",
        examples_per_epoch=4, noise_seed=1,
    )
    # No step cap: the tiny t5 corpus is a handful of batches, and draining
    # the epoch guarantees the KD (analyst) and kd_anchor (player anchor)
    # buckets actually train. Anchor weight 1.0 here (vs the production
    # 0.25) so the tiny corpus reliably yields anchor batches.
    cfg = TrainConfig(
        label="selftest_t7", epochs=1, max_steps=None, save_steps=999,
        micro_batch=2, grad_accum=1, holdout_fraction=0.0,
        log_steps=1,
    )
    rc = run_training([src, psrc, asrc], cfg)
    assert rc == 0, f"run_training returned {rc}"
    run_dir = _newest("logs/train_selftest_t7_*")
    rows = [
        json.loads(line)
        for line in (run_dir / "train_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    losses = [row["loss"] for row in rows if "loss" in row]
    assert losses and all(l == l for l in losses), (
        f"no finite losses logged in {run_dir}"
    )
    return (
        f"{len(losses)} step(s) on {src.name}+{psrc.name}+{asrc.name}, "
        "losses " + ", ".join(f"{l:.3f}" for l in losses[:4])
    )


#: One small datagen workload, shared by t8 (serial) and t9 (--parallel 3)
#: so their seconds_per_generation are directly comparable. Sized for the
#: parallel measurement: 3 games so each of t9's 3 workers plays exactly
#: one (no straggler imbalance beyond game-length variance), 4 moves so the
#: phase-locked steady state (agent/parallel_gen.py) outweighs the one-off
#: re-sync cost. The old 2x3 workload was mostly ramp and tail, which is
#: why its speedup read as noise.
_TIMING_GAMES = 3
_TIMING_MOVES = 4
_TIMING_WORKLOAD = ["--games", str(_TIMING_GAMES),
                    "--max-moves", str(_TIMING_MOVES), "--seed", "11"]
#: Weekend-shaped estimator (t11): occupy ``--parallel 12`` with 12 games
#: and 4 moves so the measurement is not ramp-dominated (8x4 at p12
#: would leave four workers idle).
_T11_GAMES = 12
_T11_MOVES = 4
_T11_PARALLEL = 12


def _warmed_timed_datagen(
    label: str,
    parallel: int,
    extra_args: list[str] | None = None,
) -> dict:
    """Run a datagen workload through the REAL harness with startup
    excluded: the process-singleton model is loaded and warmed (one
    untimed generation) before run_generation's wall clock starts."""
    from agent.model import get_model
    from training.generate_game_traces import build_parser, run_generation

    model = get_model()
    with tempfile.TemporaryDirectory(prefix="selftest_warmup_") as tmp:
        img = _tiny_png(Path(tmp) / "warm.png", seed=3)
        model.generate([{"role": "user", "content": [
            {"type": "image", "url": str(img)},
            {"type": "text", "text": "One word: bright or dark?"},
        ]}], max_new_tokens=8)  # warmup, untimed

    out_dir = REPO_ROOT / "data_game" / label
    if out_dir.exists():
        shutil.rmtree(out_dir)
    workload = extra_args if extra_args is not None else _TIMING_WORKLOAD
    args = build_parser().parse_args(
        ["--label", label, "--parallel", str(parallel)] + list(workload)
    )
    summary = run_generation(args)
    assert summary["generations"] > 0, summary
    assert summary["seconds_per_generation"], summary
    return summary


def _format_datagen_timing(summary: dict, *, serial_note: str = "") -> str:
    from training.timing_est import estimate_full_run, hours

    s_gen = summary["seconds_per_generation"]
    warm = summary.get("warmup_s")
    steady = summary.get("steady_s_per_gen")
    est_h = summary.get("epoch_3000_hours")
    if est_h is None and warm is not None:
        est = estimate_full_run(
            warm, summary.get("warmup_gens") or 1,
            steady, 3000,
        )
        est_h = hours(est)
    blended_h = 3000 * s_gen / 3600
    parts = [
        f"blended {s_gen:.1f}s/gen over {summary['generations']} gens "
        f"({summary['wall_seconds']:.0f}s wall{serial_note})",
    ]
    if warm is not None:
        parts.append(
            f"warmup {warm:.0f}s / {summary.get('warmup_gens')} gens"
        )
    if steady is not None:
        parts.append(f"steady {steady:.1f}s/gen")
    if est_h is not None:
        parts.append(f"3000-gen estimate {est_h:.1f}h (warmup+steady)")
    else:
        parts.append(f"3000-gen blended {blended_h:.1f}h (no leftover)")
    return "; ".join(parts)


def t8_timing() -> str:
    """Per-generation timing of REAL serial datagen + epoch extrapolation.
    GPU + NAMS required.

    Reports warmup vs steady-state separately. The 3000-gen number is
    ``warmup + (3000 - n_warmup) * steady``, not ``3000 * mean``. t9
    reuses this run as its serial baseline.
    """
    summary = _warmed_timed_datagen("selftest_t8_serial", parallel=1)
    return _format_datagen_timing(summary, serial_note=", serial")


def t9_parallel() -> str:
    """t8's exact workload at ``--parallel 3``, compared on
    ``seconds_per_generation``. GPU + NAMS; run t8 FIRST (its
    generation_stats.json is the serial baseline).

    With the phase-locking dispatcher (agent/parallel_gen.py), concurrent
    sessions should lock into the same round phase and left-pad mixed
    lengths into one batch -- expect a solid speedup, not
    the x1.18 the old fixed-window dispatcher measured. If it reads
    x~1.0-1.2, check the `dispatch: group of N [reason]` lines in the run
    log (are groups forming?) and `batch_mode` in llm_calls.jsonl (did
    padding engage?). The speedup is still REPORTED, not asserted; the
    only assertion is the slowdown tripwire (dispatcher pathology).
    """
    base = (REPO_ROOT / "data_game" / "selftest_t8_serial"
            / "generation_stats.json")
    assert base.is_file(), "run t8 first (its serial run is the baseline)"
    serial = json.loads(base.read_text(encoding="utf-8"))
    s_ser = serial["seconds_per_generation"]
    assert serial["parallel"] == 1 and s_ser, serial
    assert serial.get("games") == _TIMING_GAMES, (
        f"t8 baseline played {serial.get('games')} game(s) but the current "
        f"timing workload is {_TIMING_GAMES} -- the workload definition "
        "changed since that run; rerun t8 first"
    )

    summary = _warmed_timed_datagen("selftest_t9_par3", parallel=3)
    s_par = summary["seconds_per_generation"]
    speedup = s_ser / s_par
    # Tripwire only: --parallel 3 must not be catastrophically SLOWER
    # than serial (that would mean dispatcher pathology, e.g. phase-lock
    # holds gone wrong). Wins are evidence, not assertions.
    assert s_par <= 1.6 * s_ser, (
        f"--parallel 3 much slower than serial: {s_par:.1f} vs "
        f"{s_ser:.1f} s/gen -- dispatcher pathology?"
    )
    return (
        f"serial {s_ser:.1f}s/gen ({serial['generations']} gens, "
        f"{serial['wall_seconds']:.0f}s wall) vs --parallel 3 "
        + _format_datagen_timing(summary)
        + f"; speedup x{speedup:.2f} (low? check 'dispatch: group of N' "
        "and batch_mode in llm_calls.jsonl)"
    )


def t11_weekend_est() -> str:
    """Weekend-shaped datagen estimate: 12 games × 4 moves at --parallel 12.

    Does not require t8. Prints warmup vs steady and the 3000-gen
    estimate ``warmup + (3000 - n_warmup) * steady``. Target wall
    under an hour after the CUDA warmup generate.
    """
    extra = [
        "--games", str(_T11_GAMES),
        "--max-moves", str(_T11_MOVES),
        "--seed", "11",
    ]
    summary = _warmed_timed_datagen(
        "selftest_t11_p12", parallel=_T11_PARALLEL, extra_args=extra,
    )
    return "weekend-shaped p12: " + _format_datagen_timing(summary)


#: t10 profiles the train loop on a REAL datagen corpus. Default: the
#: 2026-07-30 overnight run (3000 generations, game-length contexts -- the
#: corpus that exposed all three training OOMs; the four VRAM rules that
#: fixed them live in train.weighted_loss's docstring). Override with
#: T10_DATAGEN_LABEL=<label> to profile a different data_game/<label>/.
_T10_LABEL = os.environ.get("T10_DATAGEN_LABEL", "overnight_iter1")
_T10_BATCHES_PER_SOURCE = 4
#: Peak-VRAM tripwire: the box is ~95 GiB; the overnight OOM happened at
#: 86.85 GiB held + 18.52 GiB requested. If profiling peaks above this,
#: do NOT launch the weekend run.
_T10_VRAM_LIMIT_GIB = 88.0


def t10_traintime() -> str:
    """Timed train micro-batches from EVERY loss category, on the real
    overnight corpus, + a whole-epoch runtime estimate. GPU required; no
    NAMS. NO CHECKPOINT IS SAVED (this stage never calls save_checkpoint).

    Categories = data sources: GameTraceSource (player records, weighted
    CE -- the RL/"REINFORCE" signal), PlayerAnchorSource (kd_anchor -- the
    player trust region; teacher = base here, no anchor checkpoint),
    AnalystTraceSource (KD vs the frozen base -- the analyst anchor), and
    every enabled manifest source. For each: 4 real micro-batches
    (collation + forward + backward, KD incl.
    the teacher forward) through the same
    build_model/Collator/weighted_loss/PagedAdamW8bit stack as
    run_training, timed with CUDA sync, with per-source peak VRAM (this is
    the pre-launch check on weighted_loss's four VRAM rules; consolidated
    stage-10 note in TO_TEST.md).

    The epoch estimate uses run_training's own batch arithmetic
    (weight-scaled contributions / micro_batch, + optimizer steps every
    grad_accum batches). It slightly UNDERestimates a real epoch: bucket
    remainders add a few short batches, and save-time eval hooks (held-out
    loss + probes, ~3-5 min per save) are not included.
    """
    import math
    import random as pyrandom
    import time

    import torch

    from agent.config import CONFIG
    from agent.model import ADAPTERS, spec_for
    from training.external_data import sources_from_manifest
    from training.game_traces import (
        AnalystTraceSource,
        GameTraceSource,
        PlayerAnchorSource,
    )
    from training.train import (
        Collator,
        PrefixKVRuntime,
        TrainConfig,
        attach_neftune,
        build_model,
        epoch_batches,
        materialize,
        resolve_terminator_id,
        weighted_loss,
    )

    traces_dir = REPO_ROOT / "data_game" / _T10_LABEL
    assert (traces_dir / "traces.jsonl").is_file(), (
        f"No generated data to use for the simulated training run: "
        f"{traces_dir}/traces.jsonl does not exist. t10 profiles a REAL "
        "datagen corpus -- run a datagen (training/generate_game_traces) "
        "first, or point T10_DATAGEN_LABEL at an existing "
        "data_game/<label> directory."
    )
    # Exactly the weekend run's source stack (run_weekend.train_one_epoch).
    sources = [
        GameTraceSource(traces_dir / "traces.jsonl"),
        PlayerAnchorSource(traces_dir / "traces.jsonl"),
        AnalystTraceSource(traces_dir / "analyst_traces.jsonl"),
        *sources_from_manifest(),
    ]
    cfg = TrainConfig(label="selftest_t10")  # defaults = the real recipe
    src_weights = {s.name: s.weight for s in sources}

    print(f"[t10] corpus {traces_dir.name} + {len(sources) - 3} manifest "
          "source(s); materializing (expect ~10-15 min: game-frame "
          "noising + manifest loading + token fence)...", flush=True)
    t0 = time.perf_counter()
    from PIL import Image
    from transformers import AutoProcessor

    from training.token_fence import measure_image_soft_tokens

    spec = spec_for(cfg.architecture or CONFIG.model_key)
    fence_proc = AutoProcessor.from_pretrained(
        spec.hf_id, token=CONFIG.hf_token,
        trust_remote_code=spec.trust_remote_code,
    )
    with tempfile.TemporaryDirectory(prefix="t10_fence_") as _td:
        _img = Path(_td) / "m.png"
        Image.new("RGB", (32, 32), (18, 18, 18)).save(_img)
        image_soft = measure_image_soft_tokens(fence_proc, str(_img))
    by_source = materialize(
        sources, cfg, processor=fence_proc, image_soft_tokens=image_soft,
    )
    setup_data_s = time.perf_counter() - t0
    assert by_source, "materialize produced no sources"
    print(f"[t10] materialized {sum(len(v) for v in by_source.values())} "
          f"examples from {len(by_source)} source(s) in "
          f"{setup_data_s / 60:.1f} min; loading 4-bit model + LoRA...",
          flush=True)

    t0 = time.perf_counter()
    model, processor, _targets, _proj = build_model(spec, cfg, CONFIG.hf_token)
    attach_neftune(model, cfg.neftune_alpha)
    terminator = resolve_terminator_id(
        model, getattr(processor, "tokenizer", processor)
    )
    collator = Collator(processor, ADAPTERS[spec.family], terminator,
                        compute_dtype=torch.bfloat16, device=cfg.device)
    import bitsandbytes as bnb
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(params, lr=cfg.lr,
                                         weight_decay=cfg.weight_decay)
    model.train()
    setup_model_s = time.perf_counter() - t0
    print(f"[t10] model ready in {setup_model_s / 60:.1f} min; timing "
          f"{_T10_BATCHES_PER_SOURCE} micro-batches per source (warmup "
          "first, untimed)...", flush=True)

    def _one_batch(exs: list) -> float:
        """One real training micro-batch (collation + fwd + bwd), timed."""
        torch.cuda.synchronize()
        t = time.perf_counter()
        built = collator.build_batch(exs)
        loss = weighted_loss(
            model, built["model_inputs"], built["weights"],
            loss_kind=exs[0].loss,
            prefix_kv=prefix_state,
            prefix_len=exs[0].prefix_n_tokens,
            prefix_hash=exs[0].prefix_hash,
            kd_chunk=cfg.kd_lm_head_chunk,
        )
        assert torch.isfinite(loss), f"non-finite loss on {exs[0].source}"
        (loss / cfg.grad_accum).backward()
        torch.cuda.synchronize()
        return time.perf_counter() - t

    def _opt_step() -> float:
        torch.cuda.synchronize()
        t = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    rng = pyrandom.Random(0)
    per_source: dict[str, dict] = {}
    opt_s: float | None = None
    warmed = False
    prefix_state = PrefixKVRuntime()
    for name, exs in sorted(by_source.items()):
        batches = epoch_batches(list(exs), cfg.micro_batch, rng)
        assert batches, f"source {name} materialized but produced no batches"
        if not warmed:
            # One untimed batch: CUDA context, allocator pools, cudnn
            # autotuning all land here instead of in source #1's numbers.
            _one_batch(batches[0])
            _opt_step()
            warmed = True
        torch.cuda.reset_peak_memory_stats()
        times = [_one_batch(b)
                 for b in batches[:_T10_BATCHES_PER_SOURCE]]
        step_s = _opt_step()
        prefix_state.opt_steps += 1
        if (cfg.prefix_kv_refresh_steps > 0
                and prefix_state.opt_steps % cfg.prefix_kv_refresh_steps == 0):
            prefix_state.cache = None
            prefix_state.key = None
        opt_s = step_s if opt_s is None else min(opt_s, step_s)
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        # run_training's own arithmetic for this source's share of an epoch
        # (micro_batch_cap sources ride in smaller batches -> more of them)
        eff_mb = min(cfg.micro_batch, exs[0].batch_cap or cfg.micro_batch)
        n_epoch_batches = math.ceil(
            max(1, round(src_weights.get(name, 1.0) * len(exs))) / eff_mb
        )
        per_source[name] = {
            "loss_kind": batches[0][0].loss,
            "n_examples": len(exs),
            "mean_batch_s": sum(times) / len(times),
            "peak_gib": peak_gib,
            "epoch_batches": n_epoch_batches,
        }
        print(f"[t10] {name}[{batches[0][0].loss}]: "
              f"{per_source[name]['mean_batch_s']:.2f}s/batch over "
              f"{len(times)}, peak {peak_gib:.1f} GiB", flush=True)
        assert peak_gib < _T10_VRAM_LIMIT_GIB, (
            f"source {name} peaked at {peak_gib:.1f} GiB (> "
            f"{_T10_VRAM_LIMIT_GIB} tripwire) -- the weekend run would "
            "OOM; shrink micro_batch for this bucket before launching"
        )

    total_batches = sum(s["epoch_batches"] for s in per_source.values())
    train_s = sum(s["epoch_batches"] * s["mean_batch_s"]
                  for s in per_source.values())
    train_s += (total_batches / cfg.grad_accum) * (opt_s or 0.0)
    epoch_h = (setup_data_s + setup_model_s + train_s) / 3600

    lines = [
        f"{name}[{s['loss_kind']}]: {s['mean_batch_s']:.2f}s/batch, "
        f"peak {s['peak_gib']:.1f}GiB, {s['epoch_batches']} batches/epoch"
        for name, s in per_source.items()
    ]
    return (
        f"epoch estimate ~{epoch_h:.1f}h (warmup setup "
        f"{(setup_data_s + setup_model_s) / 60:.0f}min + "
        f"{total_batches} steady micro-batches; two held-out hooks at "
        f"save_steps={cfg.save_steps} not timed -- measure one and "
        f"multiply by 2) -- " + "; ".join(lines)
    )


# ================================================================== runner

STAGES: list[tuple[str, str, "callable"]] = [
    ("t0-env", "imports, versions, CUDA, NAMS pref round-trip", t0_env),
    ("t1-pure", "pure-python units", t1_pure),
    ("t2-data", "materialized data vs manifest", t2_data),
    ("t3-model", "4-bit load + forward/backward", t3_model),
    ("t4-train", "batch parity + smoke train + rollback", t4_train),
    ("t5-datagen", "parallel datagen smoke", t5_datagen),
    ("t6-ab", "batched vs solo generation", t6_ab),
    ("t7-e2e", "traces -> train steps", t7_e2e),
    ("t8-timing", "real serial datagen s/gen + epoch extrapolation", t8_timing),
    ("t9-parallel", "t8's workload at --parallel 3, compared", t9_parallel),
    ("t10-traintime", "timed train batches per loss category + epoch "
                      "estimate", t10_traintime),
    ("t11-weekend", "12x4 at --parallel 12 weekend datagen estimate",
     t11_weekend_est),
]


def _resolve(arg: str) -> list[tuple[str, str, "callable"]]:
    if arg == "all":
        return STAGES
    picked = [s for s in STAGES if s[0] == arg or s[0].split("-")[0] == arg]
    if not picked:
        raise SystemExit(
            f"unknown stage {arg!r}; stages: "
            + ", ".join(s[0] for s in STAGES) + ", all"
        )
    return picked


def main(argv: list[str] | None = None) -> int:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    os.chdir(REPO_ROOT)  # relative paths (logs/, weights/, data_*) anchor here
    failures = 0
    for stage_id, _desc, fn in _resolve(args[0]):
        try:
            evidence = fn()
            print(f"TEST {stage_id} PASS: {evidence}", flush=True)
        except BaseException as exc:
            failures += 1
            traceback.print_exc()
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            print(f"TEST {stage_id} FAIL: {first_line}", flush=True)
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
