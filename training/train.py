"""Source-agnostic QLoRA training loop for the game_saddle self-training project.

Design record (the full rationale lives in TRAINING_OVERVIEW.md; the one-line
justifications are repeated here so the file is self-explanatory):

DATA MODEL. Everything trainable is a :class:`TrainingExample`: chat
``messages`` (the same HF content-list format ``agent/model.py`` uses, text +
image parts), a ``target_text`` (the assistant reply to train on), and
optional ``span_weights`` -- ``(char_start, char_end, weight)`` triples over
``target_text``. Sources (game traces, arithmetic replay, planted errors,
video/audio sets, ...) are :class:`DataSource` objects; stage 1 ships only
:class:`JsonlSource` so the loop is testable end to end.

ONE LOSS FOR BOTH LABEL TYPES. Weighted token cross-entropy: prompt tokens
weigh 0; target tokens weigh 1.0 unless a span says otherwise. A NEGATIVE
span weight means bounded UNLIKELIHOOD (``-log(1-p)``, |w| as emphasis) --
active suppression with a floored objective, never negative CE (which is
unbounded below and caused the 2026-08-01 collapse; see
:func:`weighted_loss`, NEGATIVE WEIGHTS). Plain SFT and RL-style per-token
quality vectors are the same code path. Per-example loss is normalized by
the sum of ABSOLUTE token weights so annotated and plain examples mix at
comparable gradient scale; because that normalization cancels any uniform
factor on a reply's span weights, reply-wide reward scaling rides
``TrainingExample.example_weight`` instead, applied AFTER normalization
(:func:`weighted_loss`, SHAPE VS SCALE).

THREE LOSS KINDS. ``TrainingExample.loss`` selects "ce" (above -- teach the
dataset's targets; used where we want to STRENGTHEN, e.g. arithmetic replay),
"kd" (knowledge distillation to the base model -- soft cross-entropy
against the frozen base's distribution over the same target positions; used
where we want to PRESERVE, e.g. general reasoning/instruction/VQA replay,
see TRAINING_EXTRA_DATASETS.md), or "kd_anchor" (same soft cross-entropy,
but the teacher is the PARENT CHECKPOINT the run resumed from -- an
RLHF-style trust region that bounds how far one epoch can drift, used by
``PlayerAnchorSource``; with no ``anchor_checkpoint`` configured it falls
back to the base, which IS the parent on an epoch-1-from-base run). KD
needs no stored teacher: ``model.disable_adapter()`` gives the base forward
in the same process, and the anchor teacher is a second frozen PEFT adapter
loaded from the parent checkpoint (see :func:`_base_model_logits`).
Teacher/student softmaxes are computed over the TARGET POSITIONS ONLY
(a full-sequence float softmax at a 262k vocab would be GBs). All kinds
use the same span weights and the same normalization.

SEQUENCE = EXACTLY WHAT INFERENCE PRODUCES. Trained ids are
``prompt_ids + content_ids + [end-of-turn]`` where ``prompt_ids`` come from
``apply_chat_template(..., add_generation_prompt=True)`` -- byte-identical to
the prefix ``VLModel.generate`` builds -- and ``content_ids`` tokenize
``target_text`` with an offset mapping (which is how char spans become token
weights). No train/inference template mismatch.

IMAGES ARE FIRST-CLASS. The model's own AutoProcessor runs over the full
messages, so batches carry pixel tensors and the forward pass is the
multimodal forward. An example that declares an image but produces no pixel
tensor is a hard error (no silent text-only degradation). Vision/audio
towers stay frozen (name-excluded from LoRA); the vision embedder
(``embed_vision`` on Gemma 4) trains via PEFT ``modules_to_save`` and so
rides inside the adapter checkpoint. Micro-batches are length-bucketed and
RIGHT-padded (:meth:`Collator.build_batch`; causal attention with
weight-0 pads). Inference left-pads mixed lengths so every row ends on
the same last index. Effective batch = micro_batch * grad_accum. A
source may cap its own micro-batch (``TrainingExample.batch_cap``) when its
loss needs more VRAM per example than the default allows -- the four VRAM
rules that shape the loss live in :func:`weighted_loss`'s docstring.

RECIPE (flags override): 4-bit NF4 + double quant + bf16 compute (QLoRA,
Dettmers et al. 2023); LoRA r=32/alpha=64/dropout=0.05 on all language-model
linears (all-linear beats attention-only in the QLoRA ablations); paged 8-bit
AdamW; peak LR 3e-6 with grad clip 0.1, cosine decay to 10% of peak with 3%
warmup. THE LR IS RL-SCALE, NOT SFT-SCALE (2026-08-05): the primary corpus
is the model's own graded output, and the published Gemma-family online-RL
recipes cluster at 3e-6..1e-5 with max_grad_norm ~0.1 (Google Tunix GRPO
3e-6; HF/Unsloth GRPO 5e-6, clip 0.1). The previous 1e-4 was the QLoRA SFT
reference ("LoRA wants ~10x the full-FT LR") -- correct for curated
external datasets, ~30x too hot for self-generated data, where it drove
per-epoch drift the guards then had to fight (aug4 postmortem). One LR for
every source: all sources share one optimizer over the same LoRA params,
and the game/replay mixture is set by per-epoch example counts and weights,
not by LR. Weight decay 0.0 on LoRA params (decay fights the low-rank
update); NEFTune embedding noise alpha=5 on by default (Jain et al. 2023:
consistently helps small-data SFT); fixed seed. Deliberately omitted: label
smoothing (distorts move-token confidence), sequence packing (incompatible
with per-example images + span weights), adapter EMA (overkill at this
scale).

CHECKPOINTS. Periodic PEFT-adapter saves to
``weights/<architecture>/<label>_step<K>/`` plus ``train_meta.json``. A
checkpoint is an adapter, never a full model copy; the notebooks/scripts load
it on top of the HF base via the [default]/checkpoint dropdowns.

ROLLBACK. A BASELINE eval runs at step 0 (checkpoint saved + every hook
scored BEFORE the first optimizer step), so a collapse can never hide in
front of the first eval and a rollback target always exists. After every
subsequent save, registered eval hooks run: held-out loss on a reserved
slice, reported PER SOURCE (each source gets its own guard -- for KD
sources held-out KD loss IS the drift-from-base early-warning metric),
plus any ``extra_hooks`` the run script attaches (e.g. the exact-match
probes from ``training/probes.py``). Regressions are TWO-TIER (sized by
the 2026-08-01 collapse, a 70x blowup -- noise must never trigger weight
surgery): a SOFT regression (worse than best-ever by
``regression_tolerance``) only logs a WARNING, unless the same metric
stays soft-regressed ``soft_streak_limit`` evals in a row (persistent
drift, not noise); a HARD regression (worse than best-ever by
``hard_multiplier``, or past the guard's absolute ``ceiling`` where one
is set) triggers ``--on-regression warn|rollback|abort`` (default
rollback). Rollback restores ``last_good_ckpt`` -- the newest checkpoint
whose eval had NO hard/escalated regression -- never the checkpoint that
just regressed. Two exceptions to that machinery (both 2026-08-05, the
aug4 postmortem):

* WARN-ONLY GUARDS (``DataSource.guard_warn_only``, set by the manifest
  loader on every KD replay source): detection is unchanged but a hard
  hit is demoted to a loud DRIFT WARNING + ``drift_warning`` event --
  drift-from-base is worth watching, not worth discarding a run over.
* CONSECUTIVE-ROLLBACK STOP: rollbacks at two consecutive evals mean the
  regression is structural (rollback restores weights, not the data/LR
  position, so the guard re-fires forever -- both aug4 epochs burned
  their second half in that loop and could only end at step 0). The run
  ends early, loudly, with a normal ``done`` event standing behind
  ``last_good_checkpoint`` (``ended_early`` names the reason).

Hooks are callables ``hook(ctx: TrainContext) -> dict`` so they can
generate, not just score.

LOGGING. ``logs/train_<label>_<stamp>/``: config.json (resolved config +
seed + git rev + discovered LoRA target modules), train_log.jsonl + .txt
(per-step loss, per-source loss, LR, grad norm), events.jsonl (saves, evals,
rollbacks), eval_log.jsonl -- ONE FLAT ROW PER EVALUATION with every
metric (each source's held-out loss, each probe accuracy) as its own key,
so plotting any metric over training is a one-liner
(``pandas.read_json(..., lines=True)``) -- plus three crash-forensics
files flushed and fsynced on every write so a SIGKILL still leaves the
last successful record: ``heartbeat.json`` (the in-flight micro-batch:
sources, token lengths, packed B/T, GPU MiB), ``last_step.json`` (every
optimizer step, not every ``log_steps``), and ``crash.txt`` (traceback
when Python lives long enough to raise). Non-finite loss or grad_norm
aborts with a ``nonfinite_*`` event; they are not a silent continue.

NOTE (remote-environment rule): this file cannot be executed on the local
editing box (no torch/transformers/GPU). The default ``--projector-module``
(``embed_vision``) matches Gemma 4 / Gemma 4 Unified in transformers >= 5.10
(``model.embed_vision``; there is no ``multi_modal_projector``). An
unresolvable name still fails loudly with candidate module names from
``model.named_modules()``.

LIBRARY, NOT A RUN. This module is the reusable loop; it knows nothing about
any specific training run. All knobs live in the :class:`TrainConfig`
dataclass and each concrete run is a SHORT separate script that builds its
``DataSource`` list + config and calls :func:`run_training` (copy
``training/run_first_iteration.py`` per run)::

    from training.train import JsonlSource, TrainConfig, run_training
    run_training([JsonlSource("batch1.jsonl")], TrainConfig(label="iter1"))

A generic CLI front-end is kept for ad-hoc runs (from the repo root;
``python training/train.py ...`` also works -- the module inserts the repo
root into sys.path when run as a plain file)::

    python -m training.train --data batch1.jsonl batch2.jsonl:0.5 \
        [--architecture gemma-4-12b] [--label episode1] \
        [--resume-checkpoint <name>] [--epochs 1] ...

``--data`` accepts ``path`` or ``path:weight`` (mixture weight, default 1.0;
weight w resamples the source to ~w x its size per epoch); every other flag
maps 1:1 onto a TrainConfig field.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import math
import os
import random
import subprocess
import sys
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

# Support ``python training/train.py`` in addition to ``python -m
# training.train``: run as a plain file, sys.path[0] is training/ and the
# ``agent`` package would not import.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# FRAGMENTATION GUARD. weighted_loss passes a per-batch ``logits_to_keep``
# tail, so kept-logit tensors come in many different sizes; the default
# CUDA caching allocator fragments badly under variable-size multi-GiB
# allocations (the 2026-07-31 t10 OOM showed 14.13 GiB "reserved but
# unallocated" -- memory the process owned but could not use).
# ``expandable_segments`` lets the allocator grow/shrink segments instead of
# stranding them. Must be set BEFORE the first CUDA allocation, hence at
# module import; ``setdefault`` so an explicit user setting wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logger = logging.getLogger("train")


# ============================================================== data model

#: Loss kinds a TrainingExample may carry: "ce" = weighted token
#: cross-entropy on the target text (strengthen); "kd" = soft cross-entropy
#: against the frozen base model's distribution (preserve); "kd_anchor" =
#: soft cross-entropy against the PARENT checkpoint's distribution (trust
#: region -- bound this epoch's drift; module docstring, THREE LOSS KINDS).
VALID_LOSSES = ("ce", "kd", "kd_anchor")


@dataclass
class TrainingExample:
    """One trainable unit. ``messages`` is the HF chat content-list format
    (see agent/model.py); ``target_text`` is the assistant reply to train on;
    ``span_weights`` are (char_start, char_end, weight) triples over
    ``target_text`` -- absent means plain SFT (every target token weighs 1);
    ``loss`` picks the loss kind (see VALID_LOSSES); ``batch_cap`` (usually
    None) caps the micro-batch this example may ride in -- for sources
    whose targets span nearly the whole sequence, where full micro-batches
    of kept logits would OOM (see weighted_loss; per-example loss
    normalization means the cap changes memory, never results).

    ``example_weight`` is the example's REWARD SCALE, applied to its
    normalized loss (weighted_loss, SHAPE VS SCALE): span_weights carry
    only *within-reply* emphasis -- per-example normalization deliberately
    cancels any uniform factor on them -- so "this whole example matters
    2x / 0.1x as much" must ride here to reach the gradient at all."""

    messages: list[dict]
    target_text: str
    span_weights: list[tuple[int, int, float]] | None = None
    loss: str = "ce"
    source: str = "unknown"
    meta: dict = field(default_factory=dict)
    batch_cap: int | None = None
    example_weight: float = 1.0
    #: Token length of the trained sequence (prompt + target + terminator).
    #: Set by materialize (encode-first). 0 means "not measured" --
    #: fabricated selftest examples may leave it 0; the fence then does
    #: not drop them. Missing-after-materialize is a hard error.
    n_tokens: int = 0
    #: sha256 of the system dump (or ``no-system``). Bucket + prefix-KV key.
    prefix_hash: str = "no-system"
    #: Token length of the system-only prefix. 0 = no cacheable prefix.
    prefix_n_tokens: int = 0

    def declares_image(self) -> bool:
        for m in self.messages:
            content = m.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        return True
        return False


class DataSource(ABC):
    """A named stream of TrainingExamples with a mixture weight.

    Future sources (game traces, replay sets, planted errors, ...) subclass
    this; train.py itself never learns anything source-specific.

    ``guard_ceiling``: optional ABSOLUTE bound for this source's held-out
    loss guard (see :class:`MetricGuard`) -- a source that knows its own
    catastrophic threshold (e.g. the analyst KD anchor) declares it here,
    so the generic trainer never hardcodes source names.

    ``guard_relative``: set False for DRIFT-METER sources (KD anchors)
    whose held-out loss starts at its floor and only rises -- their guard
    becomes ceiling-only (MetricGuard.relative rationale).

    ``guard_warn_only``: this source's guard NEVER triggers rollback/abort
    -- regressions are logged (loudly) and nothing else. For KD replay
    sources: their metric is drift-from-base, which we WANT to watch but
    which must not have weight-surgery authority (2026-08-05 postmortem:
    relative guards on drift meters discarded two full epochs)."""

    name: str = "source"
    weight: float = 1.0
    guard_ceiling: float | None = None
    guard_relative: bool = True
    guard_warn_only: bool = False

    @abstractmethod
    def examples(self) -> Iterator[TrainingExample]:
        ...


class JsonlSource(DataSource):
    """Reference DataSource: one JSON object per line with keys
    ``messages`` (required), ``target_text`` (required), ``span_weights``
    (optional, list of [start, end, weight]), ``loss`` (optional "ce"|"kd",
    default = the constructor's ``default_loss``), ``meta`` (optional).

    Malformed lines are hard errors with the line number -- a training set
    that silently drops examples is worse than one that refuses to load."""

    def __init__(self, path: str | Path, weight: float = 1.0,
                 default_loss: str = "ce"):
        self.path = Path(path)
        self.name = self.path.stem
        self.weight = weight
        if default_loss not in VALID_LOSSES:
            raise ValueError(f"JsonlSource: bad default_loss {default_loss!r}")
        self.default_loss = default_loss
        if not self.path.is_file():
            raise FileNotFoundError(f"JsonlSource: no such file: {self.path}")

    def examples(self) -> Iterator[TrainingExample]:
        with open(self.path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    messages = obj["messages"]
                    target_text = obj["target_text"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(
                        f"{self.path}:{lineno}: bad training example "
                        f"({type(exc).__name__}: {exc})"
                    ) from exc
                spans = obj.get("span_weights")
                if spans is not None:
                    spans = [(int(s), int(e), float(w)) for s, e, w in spans]
                loss = obj.get("loss", self.default_loss)
                if loss not in VALID_LOSSES:
                    raise ValueError(
                        f"{self.path}:{lineno}: bad loss kind {loss!r} "
                        f"(expected one of {VALID_LOSSES})"
                    )
                yield TrainingExample(
                    messages=messages,
                    target_text=target_text,
                    span_weights=spans,
                    loss=loss,
                    source=self.name,
                    meta=obj.get("meta", {}),
                )


def parse_data_arg(arg: str) -> JsonlSource:
    """``path`` or ``path:weight``. The rsplit tolerates ':' in paths only if
    the trailing segment is not a float -- ambiguous names should just be
    renamed."""
    if ":" in arg:
        head, tail = arg.rsplit(":", 1)
        try:
            return JsonlSource(head, weight=float(tail))
        except ValueError:
            pass
    return JsonlSource(arg)


# ========================================================= run configuration

@dataclass
class TrainConfig:
    """Every knob of one training run (defaults = the TRAINING_OVERVIEW.md
    recipe). Data sources are NOT part of the config -- they are live objects
    passed to :func:`run_training` alongside it. Run scripts build one of
    these directly; the CLI maps its flags onto the same fields 1:1."""

    # run identity
    label: str = "episode"          #: names the log dir and the checkpoints
    architecture: str | None = None  #: MODEL_REGISTRY key; None = MODEL_KEY env
    resume_checkpoint: str | None = None  #: name under weights/<architecture>/
    #: checkpoint (under weights/<architecture>/) whose adapter serves as
    #: the FROZEN teacher for "kd_anchor" examples -- normally the same
    #: checkpoint as resume_checkpoint (the parent this epoch started
    #: from). None = kd_anchor teaches against the bare base model, which
    #: is exactly right for an epoch-1-from-base run (the base IS the
    #: parent). See the module docstring, THREE LOSS KINDS.
    anchor_checkpoint: str | None = None

    # schedule
    epochs: int = 1
    max_steps: int | None = None    #: optimizer-step cap (None = epochs decide)
    #: RL-scale peak LR (2026-08-05, module docstring RECIPE): the corpus
    #: is the model's own graded output, and every published Gemma-family
    #: online-RL recipe sits at 3e-6..1e-5 -- the old 1e-4 was the SFT
    #: reference class and drove per-epoch drift/collapse.
    lr: float = 3e-6
    scheduler: str = "cosine"       #: "cosine" (with floor) or "constant"
    warmup_ratio: float = 0.03
    lr_floor: float = 0.10          #: cosine decays to this fraction of peak
    weight_decay: float = 0.0
    #: gradient-norm clip; RL recipes pair the low LR with a tight clip
    #: (Unsloth/HF GRPO use 0.1) so a single noisy reward batch cannot
    #: spike an update.
    max_grad_norm: float = 0.1
    #: examples per forward pass (length-bucketed padding; see epoch_batches).
    #: Effective batch = micro_batch * grad_accum = 16 at the defaults.
    micro_batch: int = 4
    grad_accum: int = 4

    # LoRA / regularization
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    neftune_alpha: float = 5.0      #: 0 disables NEFTune embedding noise
    #: Module trained fully via modules_to_save; "none" = LoRA only.
    #: Gemma 4 / Gemma 4 Unified: ``embed_vision`` (resolves to
    #: ``model.embed_vision``). There is no ``multi_modal_projector``.
    projector_module: str = "embed_vision"

    # environment / reproducibility
    seed: int = 17
    device: str = "cuda:0"

    # data hygiene
    #: drop (LOUDLY, per-source counts) any example whose trained sequence
    #: exceeds this many tokens (encode first; chars are not a proxy).
    #: Weekend default matches this; AnalystTraceSource uses
    #: ``max_example_tokens_analyst``.
    max_example_tokens: int = 8192
    #: Analyst fence. Same 8192 as the player/replay cap: 12288 at B=4
    #: was the 94.8 GiB probe peak (2026-09-09). Pair with
    #: AnalystTraceSource batch_cap=2.
    max_example_tokens_analyst: int = 8192
    #: Rebuild frozen prefix KV after this many optimizer steps. Default 1
    #: = every step (weights changed). Try 4 at 3e-6; do not set 200 --
    #: stale KV after many LoRA updates is a silent training-dynamics bug.
    #:
    #: Teacher (eval) uses the cache. The student does not: Gemma4Unified
    #: drops ``past_key_values`` under gradient checkpointing + train
    #: (2026-09-09: suffix T vs full-width mask). Student stays on the
    #: checkpointed full sequence. Gradient approximation: prefix
    #: forward is no_grad, so LoRA's contribution *through prefix
    #: positions' KV* is detached on the teacher path. t4 batch-parity
    #: and held-out loss are the guards.
    #:
    #: Windowing (pack_prefix_windows) makes each optimizer step
    #: source-homogeneous (all-player or all-analyst). That raises
    #: per-step gradient noise vs today's shuffled mix. If held-out
    #: drifts vs a control epoch, suspect windowing before the KV math.
    #: Kill switch: GS_TRAIN_PREFIX_KV=0.
    prefix_kv_refresh_steps: int = 1
    #: Chunk size (token positions) for KD ``lm_head`` projection.
    kd_lm_head_chunk: int = 1024

    # cadence + safety
    log_steps: int = 10
    save_steps: int = 400
    holdout_fraction: float = 0.05
    #: held-out examples PER SOURCE are capped here -- the fraction is taken
    #: of the MATERIALIZED pool (~120k examples for the default manifest),
    #: which would otherwise make every eval a ~6k-forward, hour-long affair.
    holdout_cap: int = 100
    #: reaction to a HARD regression: "warn" | "rollback" | "abort".
    #: SOFT regressions always only warn (module docstring, ROLLBACK).
    on_regression: str = "rollback"
    #: relative slack before a metric counts as SOFT-regressed (10% worse
    #: than best-ever). Soft = log a warning, keep training, keep promoting
    #: the rollback target -- one noisy dataset must not stall the run.
    regression_tolerance: float = 0.10
    #: a metric this many times worse than its best-ever is a HARD
    #: regression (rollback/abort). Sized by the real failure signature:
    #: the 2026-08-01 collapse moved the analyst KD loss 70x, not 10%.
    hard_multiplier: float = 2.0
    #: a metric SOFT-regressed on this many CONSECUTIVE evals escalates to
    #: hard -- persistent drift is a real signal even when each step is
    #: small; isolated wobbles reset the streak.
    soft_streak_limit: int = 3
    #: rollbacks allowed per run before aborting: rollback restores the
    #: last good adapter but keeps training on the same schedule, so a
    #: persistently regressing run would otherwise oscillate (roll back,
    #: re-regress, ...) and burn the GPU weekend silently.
    max_rollbacks: int = 3


# ================================================================= logging

class TrainLogger:
    """One run directory under logs/: config.json, train_log.{jsonl,txt},
    events.jsonl, eval_log.jsonl, heartbeat.json, last_step.json,
    crash.txt. Same spirit as agent.run_logging: machine-readable +
    human-readable, and logging failures must never kill a run that is
    burning GPU-hours (they degrade to a one-time console warning).

    Appends fsync. ``heartbeat.json`` / ``last_step.json`` are replaced
    atomically so a mid-write kill cannot leave a truncated file as the
    only forensic record.
    """

    def __init__(self, label: str, base_dir: str | Path = "logs"):
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(base_dir) / f"train_{label}_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.run_dir / "train_log.jsonl"
        self.txt = self.run_dir / "train_log.txt"
        self.events = self.run_dir / "events.jsonl"
        self.eval_jsonl = self.run_dir / "eval_log.jsonl"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.last_step_path = self.run_dir / "last_step.json"
        self.crash_path = self.run_dir / "crash.txt"
        self._warned = False

    def _append(self, path: Path, text: str) -> None:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
        except Exception as exc:  # logging must not break training
            if not self._warned:
                self._warned = True
                print(f"[train] logging disabled after write failure: {exc}")

    def _write_json(self, path: Path, obj: dict) -> None:
        try:
            payload = json.dumps(
                {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                 **obj},
                default=str,
            )
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                print(f"[train] logging disabled after write failure: {exc}")

    def write_config(self, config: dict) -> None:
        try:
            (self.run_dir / "config.json").write_text(
                json.dumps(config, indent=2, default=str), encoding="utf-8"
            )
        except Exception as exc:
            print(f"[train] could not write config.json: {exc}")

    def heartbeat(self, record: dict) -> None:
        """In-flight micro-batch. Overwritten every forward; last write
        is whichever batch was running when the process died."""
        self._write_json(self.heartbeat_path, record)

    def last_step(self, record: dict) -> None:
        """Every optimizer step (not gated on ``log_steps``)."""
        self._write_json(self.last_step_path, record)

    def record_crash(self, exc: BaseException, **fields: Any) -> None:
        """Persist the traceback, then the caller re-raises."""
        tb = traceback.format_exc()
        self.event("crash", type=type(exc).__name__, msg=str(exc), **fields)
        try:
            with open(self.crash_path, "w", encoding="utf-8") as f:
                f.write(tb)
                if fields:
                    f.write("\nfields: "
                            + json.dumps(fields, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            print(tb, file=sys.stderr)

    def step(self, record: dict) -> None:
        record = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                  **record}
        self._append(self.jsonl, json.dumps(record, default=str) + "\n")
        parts = [f"step {record.get('step', '?'):>6}"]
        for k in ("epoch", "loss", "scaled_loss", "lr", "grad_norm",
                  "reward_mean", "parse_rate"):
            if k not in record or record[k] is None:
                continue
            v = record[k]
            parts.append(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}")
        if "source_loss" in record:
            parts.append("per-source " + json.dumps(record["source_loss"]))
        tasks = record.get("tasks")
        if tasks:
            counts = record.get("task_n") or {}
            bits = []
            for key, value in tasks.items():
                n = counts.get(key)
                if isinstance(value, float) and n is not None:
                    bits.append(f"{key}={value:.4g} n={n}")
                else:
                    bits.append(f"{key}={value}")
            parts.append("tasks " + " ".join(bits))
        self._append(self.txt, "  ".join(parts) + "\n")

    def eval_row(self, step: int, epoch: int, metrics: dict[str, float]) -> None:
        """One FLAT row per evaluation -- every metric (each source's
        held-out loss, each probe accuracy) is its own key, so any metric's
        history over training plots in one line:
        ``pandas.read_json('eval_log.jsonl', lines=True).plot(x='step', y=...)``."""
        row = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
               "step": step, "epoch": epoch, **metrics}
        self._append(self.eval_jsonl, json.dumps(row, default=str) + "\n")

    def event(self, kind: str, **fields: Any) -> None:
        record = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                  "kind": kind, **fields}
        self._append(self.events, json.dumps(record, default=str) + "\n")
        self._append(self.txt, f"== {kind}: "
                     + json.dumps(fields, default=str) + "\n")
        logger.info("event %s: %s", kind, fields)


def _nvidia_smi_used_mi() -> int | None:
    """Topline used-MiB summed over GPUs. None if nvidia-smi is unusable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        return sum(int(line.strip())
                   for line in out.stdout.splitlines() if line.strip())
    except Exception:
        return None


def _gpu_mem_snapshot() -> dict[str, Any]:
    """Allocator view + nvidia-smi topline. Must never raise."""
    snap: dict[str, Any] = {}
    smi = _nvidia_smi_used_mi()
    if smi is not None:
        snap["nvidia_smi_used_mi"] = smi
    try:
        import torch
        if not torch.cuda.is_available():
            snap["cuda"] = False
            return snap
        i = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(i)
        snap.update({
            "cuda": True,
            "device": int(i),
            "allocated_mi": round(torch.cuda.memory_allocated(i) / 1024**2, 1),
            "reserved_mi": round(torch.cuda.memory_reserved(i) / 1024**2, 1),
            "free_mi": round(free / 1024**2, 1),
            "total_mi": round(total / 1024**2, 1),
        })
    except Exception as exc:
        snap["cuda_error"] = str(exc)
    return snap


def _batch_diag(exs: list[TrainingExample],
                built: dict[str, Any] | None = None) -> dict[str, Any]:
    """What was on the GPU when we died -- sources, lengths, packed shape."""
    rows = [{
        "source": ex.source,
        "loss": ex.loss,
        "n_tokens": ex.n_tokens,
        "prefix_n_tokens": ex.prefix_n_tokens,
        "batch_cap": ex.batch_cap,
        "example_weight": ex.example_weight,
        "has_image": ex.declares_image(),
    } for ex in exs]
    out: dict[str, Any] = {
        "n": len(exs),
        "loss_kind": exs[0].loss if exs else None,
        "max_n_tokens": max((ex.n_tokens for ex in exs), default=0),
        "sum_n_tokens": sum(ex.n_tokens for ex in exs),
        "examples": rows,
    }
    if built is not None:
        ids = built.get("model_inputs", {}).get("input_ids")
        if ids is not None:
            out["packed_B"] = int(ids.shape[0])
            out["packed_T"] = int(ids.shape[1])
    return out


def _git_rev() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent, timeout=10,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ============================================================ collation

class Collator:
    """TrainingExample -> model inputs + per-position weight vector.

    The trained sequence is ``prompt_ids + content_ids + [end_of_turn]``:
    prompt via apply_chat_template(add_generation_prompt=True) exactly as
    VLModel.generate builds it, content via a plain tokenizer call whose
    offset mapping maps char spans onto token weights. Extra processor
    outputs (pixel_values, image_position_ids, token_type_ids, ...) pass
    through: id-shaped int tensors aligned with the prompt length are
    extended over the appended target tokens with fill 0; other per-example
    aux tensors (vision geometry, etc.) pass unchanged; floating tensors
    are cast to the compute dtype. ``build_batch`` stacks the aux tensors
    on the batch dim (trailing shapes must match)."""

    def __init__(self, processor: Any, adapter: Any, terminator_id: int,
                 compute_dtype: Any, device: Any):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.adapter = adapter
        self.terminator_id = terminator_id
        self.compute_dtype = compute_dtype
        self.device = device

    def build(self, ex: TrainingExample) -> dict[str, Any]:
        import torch

        norm = self.adapter.prepare_messages(ex.messages)
        prompt = self.processor.apply_chat_template(
            norm, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        if ex.declares_image() and not any(
            v.dtype.is_floating_point for v in prompt.values()
            if isinstance(v, torch.Tensor)
        ):
            raise RuntimeError(
                f"example from {ex.source!r} declares an image part but the "
                "processor produced no pixel tensor -- refusing to train "
                "text-only on an image example"
            )

        enc = self.tokenizer(
            ex.target_text, add_special_tokens=False,
            return_offsets_mapping=True,
        )
        content_ids: list[int] = enc["input_ids"]
        offsets: list[tuple[int, int]] = enc["offset_mapping"]
        if not content_ids:
            raise ValueError(f"example from {ex.source!r} has empty target_text")

        # Per-token weights over the target: default 1.0, spans override any
        # token whose char range overlaps the span. Terminator weighs 1.0
        # (emitting end-of-turn at the right moment is part of the behavior).
        content_w = [1.0] * len(content_ids)
        for (s, e, w) in ex.span_weights or []:
            for i, (ts, te) in enumerate(offsets):
                if ts < e and te > s:  # overlap
                    content_w[i] = w

        prompt_ids = prompt["input_ids"]  # [1, P]
        prompt_len = prompt_ids.shape[1]
        tail = torch.tensor([content_ids + [self.terminator_id]],
                            dtype=prompt_ids.dtype)
        input_ids = torch.cat([prompt_ids, tail], dim=1)
        n_total = input_ids.shape[1]

        weights = torch.zeros(1, n_total, dtype=torch.float32)
        weights[0, prompt_len:] = torch.tensor(content_w + [1.0])

        batch: dict[str, Any] = {"input_ids": input_ids.to(self.device)}
        for key, val in prompt.items():
            if key == "input_ids" or not isinstance(val, torch.Tensor):
                continue
            if key == "attention_mask":
                continue  # rebuilt below at full length
            if (not val.dtype.is_floating_point
                    and val.dim() == 2 and val.shape[1] == prompt_len):
                # id-shaped per-token tensor (e.g. token_type_ids): extend
                # over the target tokens with 0 (= ordinary text tokens).
                pad = torch.zeros(1, n_total - prompt_len, dtype=val.dtype)
                val = torch.cat([val, pad], dim=1)
            elif val.dtype.is_floating_point:
                val = val.to(self.compute_dtype)
            batch[key] = val.to(self.device)
        batch["attention_mask"] = torch.ones(
            1, n_total, dtype=torch.long, device=self.device
        )
        return {
            "model_inputs": batch,
            "weights": weights.to(self.device),
            # Per-example reward scale (weighted_loss, SHAPE VS SCALE):
            # kept separate from the span weights because per-example
            # normalization would cancel it there.
            "example_weight": torch.tensor(
                [float(ex.example_weight)], dtype=torch.float32,
                device=self.device,
            ),
        }

    def build_batch(self, exs: list[TrainingExample]) -> dict[str, Any]:
        """Micro-batch of examples -> one padded model input.

        RIGHT padding (training never generates, so right pad + zeroed
        attention mask is correct); padded positions carry weight 0, so they
        vanish from weighted_loss's numerator and denominator. Callers batch
        via :func:`epoch_batches`, whose buckets guarantee what this method
        asserts: same loss kind and same image count (pixel tensors must
        stack; a text row cannot share a batch with an image row)."""
        import torch

        builds = [self.build(ex) for ex in exs]
        if len(builds) == 1:
            return builds[0]

        key_sets = {tuple(sorted(b["model_inputs"])) for b in builds}
        if len(key_sets) > 1:
            raise ValueError(
                "build_batch: examples produced different model-input keys "
                f"({sorted(key_sets)}) -- the bucketing (epoch_batches) must "
                "keep image and text examples apart"
            )
        max_len = max(b["model_inputs"]["input_ids"].shape[1] for b in builds)
        pad_id = getattr(self.tokenizer, "pad_token_id", None) or 0

        def pad_to(t: Any, fill: Any) -> Any:  # [1, L] -> [1, max_len]
            if t.shape[1] == max_len:
                return t
            pad = torch.full((1, max_len - t.shape[1]), fill,
                             dtype=t.dtype, device=t.device)
            return torch.cat([t, pad], dim=1)

        batch: dict[str, Any] = {
            "input_ids": torch.cat(
                [pad_to(b["model_inputs"]["input_ids"], pad_id)
                 for b in builds]
            ),
            "attention_mask": torch.cat(
                [pad_to(b["model_inputs"]["attention_mask"], 0)
                 for b in builds]
            ),
        }
        seq_lens = [b["model_inputs"]["input_ids"].shape[1] for b in builds]
        for key in builds[0]["model_inputs"]:
            if key in batch:
                continue
            vals = [b["model_inputs"][key] for b in builds]
            # Per-token id tensors aligned with each example's sequence
            # (e.g. mm_token_type_ids): right-pad to max_len like input_ids.
            if (not vals[0].dtype.is_floating_point
                    and vals[0].dim() == 2
                    and all(v.shape[1] == sl
                            for v, sl in zip(vals, seq_lens))):
                batch[key] = torch.cat([pad_to(v, 0) for v in vals])
                continue
            # Everything else with a leading singleton batch dim -- pixel
            # tensors, image_position_ids (Gemma 4: [1, soft_tokens, 2]),
            # num_soft_tokens_per_image, etc. -- stacks on dim 0. Trailing
            # shapes must match; mismatched vision geometry is a bucket
            # bug, not something to silently pad.
            if all(v.dim() >= 1 and v.shape[0] == 1 for v in vals):
                trailing = {tuple(v.shape[1:]) for v in vals}
                if len(trailing) > 1:
                    raise ValueError(
                        f"build_batch: key {key!r} has mismatched trailing "
                        f"shapes {sorted(trailing)} across the micro-batch "
                        "-- examples with different vision geometries "
                        "cannot share a batch"
                    )
                if vals[0].dtype.is_floating_point:
                    vals = [v.to(self.compute_dtype) for v in vals]
                batch[key] = torch.cat(vals, dim=0)
                continue
            raise ValueError(
                f"build_batch: don't know how to batch key {key!r} "
                f"(shape {tuple(vals[0].shape)}, dtype {vals[0].dtype})"
            )
        weights = torch.cat([pad_to(b["weights"], 0.0) for b in builds])
        example_weight = torch.cat([b["example_weight"] for b in builds])
        return {"model_inputs": batch, "weights": weights,
                "example_weight": example_weight}


def resolve_terminator_id(model: Any, tokenizer: Any) -> int:
    """The token that ends an assistant turn, i.e. what a successful
    generation emits last. Resolution order (documented, not fuzzy): the
    tokenizer's literal '<end_of_turn>' (the Gemma convention this harness
    stops on), else the model generation_config's (first) eos, else the
    tokenizer eos. No candidate at all is a hard error."""
    tok_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    unk = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tok_id, int) and tok_id >= 0 and tok_id != unk:
        return tok_id
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, (list, tuple)) and eos:
        return int(eos[0])
    if isinstance(eos, int):
        return eos
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    raise RuntimeError(
        "cannot resolve an end-of-turn token id for this model; inspect the "
        "tokenizer on the remote box and extend resolve_terminator_id()"
    )


# ======================================================== model construction

#: Submodule-name fragments excluded from LoRA targeting: everything that is
#: not the language model proper. The discovered target list is logged so a
#: bad pattern is visible, and an empty result is a hard error.
NON_LANGUAGE_PATTERNS = ("vision", "visual", "image", "audio", "tower")


def discover_lora_targets(model: Any) -> list[str]:
    """Full names of every 4-bit linear in the language model (all-linear
    placement per the QLoRA ablation), excluding vision/audio submodules and
    any output head / embedding."""
    import bitsandbytes as bnb

    targets: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, bnb.nn.Linear4bit):
            continue
        low = name.lower()
        if any(p in low for p in NON_LANGUAGE_PATTERNS):
            continue
        if "lm_head" in low or "embed" in low:
            continue
        targets.append(name)
    if not targets:
        raise RuntimeError(
            "discover_lora_targets found no language-model Linear4bit "
            "modules; the base model may not be 4-bit quantized, or the "
            "NON_LANGUAGE_PATTERNS exclusions ate everything. Inspect "
            "model.named_modules() on the remote box."
        )
    return targets


def resolve_projector_modules(model: Any, projector_name: str) -> list[str]:
    """Full names of modules matching --projector-module (trained fully via
    modules_to_save). 'none' disables; an unresolvable name is a hard error
    listing top-level children plus candidate names containing
    embed/project/vision so the right flag is one look away (never guess
    the module tree)."""
    if projector_name.lower() == "none":
        return []
    matches = [
        name for name, _ in model.named_modules()
        if name == projector_name or name.endswith("." + projector_name)
    ]
    if not matches:
        top_level = [name for name, _ in model.named_children()]
        candidates = [
            name for name, _ in model.named_modules()
            if name and any(
                k in name.lower() for k in ("embed", "project", "vision")
            )
        ][:40]
        raise RuntimeError(
            f"--projector-module {projector_name!r} matches no module in "
            f"this model. Top-level submodules: {top_level}. Candidate "
            f"names (embed/project/vision): {candidates}. For Gemma 4 use "
            "'embed_vision' (resolves to model.embed_vision), or "
            "'--projector-module none' to train LoRA only."
        )
    return matches


def _assert_modules_float(model: Any, module_names: list[str]) -> None:
    """Hard-fail if any ``modules_to_save`` target still holds quantized
    (non-float) parameters -- PEFT cannot ``requires_grad`` those, and a
    silent skip-list mismatch is exactly how that happens."""
    if not module_names:
        return
    import bitsandbytes as bnb

    bad: list[str] = []
    for full_name, module in model.named_modules():
        if not any(
            full_name == n or full_name.startswith(n + ".")
            for n in module_names
        ):
            continue
        if isinstance(module, (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
            bad.append(full_name)
            continue
        for pname, param in module.named_parameters(recurse=False):
            if not param.is_floating_point():
                bad.append(f"{full_name}.{pname} dtype={param.dtype}")
    if bad:
        raise RuntimeError(
            "modules_to_save targets still contain quantized / non-float "
            "params (PEFT will crash with 'only Tensors of floating point "
            "dtype can require gradients'). The BitsAndBytes skip list did "
            "not protect these modules -- check that skip keys are FULL "
            "prefixes like 'model.embed_vision', not bare leaf names. "
            f"Offenders: {bad[:20]}"
        )


def build_model(
    spec: Any,
    cfg: TrainConfig,
    hf_token: str | None,
    *,
    adapter_dir: Path | str | None = None,
    is_trainable: bool = True,
):
    """Load the 4-bit base, prepare for k-bit training, wrap in LoRA.

    When ``adapter_dir`` is given, the PEFT adapter is loaded directly via
    ``PeftModel.from_pretrained`` so the checkpoint's own ``adapter_config.json``
    (including custom ``r``, ``rank_pattern``, ``alpha_pattern``, and
    ``modules_to_save``) is honored instead of ``cfg.lora_r``.
    """
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if spec.min_transformers is not None:
        import transformers
        from packaging.version import Version
        if Version(transformers.__version__) < Version(spec.min_transformers):
            raise RuntimeError(
                f"{spec.key} requires transformers>={spec.min_transformers}; "
                f"{transformers.__version__} installed."
            )

    # Keep multimodal embedders / towers + lm_head in bf16. modules_to_save
    # needs floating-point params (PEFT set_requires_grad fails on Linear4bit
    # packed weights). transformers' should_convert_module only treats a skip
    # key as a PREFIX at the START of the full module name (or an exact
    # suffix), so bare "embed_vision" does NOT protect
    # "model.embed_vision.patch_dense" -- the path must be "model.embed_vision".
    # A custom skip list also CLEARS the default lm_head skip, so lm_head is
    # listed explicitly.
    skip_modules = [
        "lm_head",
        "model.embed_vision", "model.embed_audio",
        "model.vision_tower", "model.audio_tower",
    ]
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=skip_modules,
    )
    logger.info(
        "Loading %s (%s) in 4-bit NF4 (skip quant: %s) ...",
        spec.key, spec.hf_id, skip_modules,
    )
    processor = AutoProcessor.from_pretrained(
        spec.hf_id, token=hf_token, trust_remote_code=spec.trust_remote_code,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        spec.hf_id,
        quantization_config=quant,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": cfg.device},
        token=hf_token,
        trust_remote_code=spec.trust_remote_code,
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    if adapter_dir is not None:
        adapter_path = Path(adapter_dir)
        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"build_model: no adapter_config.json under {adapter_path}"
            )
        model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=is_trainable,
        )
        peft_cfg = model.peft_config.get("default")
        raw_targets = getattr(peft_cfg, "target_modules", None) or []
        targets = [raw_targets] if isinstance(raw_targets, str) else list(raw_targets)
        raw_proj = getattr(peft_cfg, "modules_to_save", None) or []
        projector = [raw_proj] if isinstance(raw_proj, str) else list(raw_proj)
    else:
        targets = discover_lora_targets(model)
        projector = resolve_projector_modules(model, cfg.projector_module)
        _assert_modules_float(model, projector)
        lora = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
            modules_to_save=projector or None,
        )
        model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA over %d linears + %d projector module(s); trainable params "
        "%.1fM / %.1fB total",
        len(targets), len(projector), trainable / 1e6, total / 1e9,
    )
    return model, processor, targets, projector


def attach_neftune(model: Any, alpha: float) -> None:
    """NEFTune (Jain et al. 2023): uniform noise on input embeddings during
    training, scale alpha/sqrt(seq_len * dim). Registered as a forward hook
    so it is automatically inert under model.eval()."""
    if alpha <= 0:
        return
    import torch

    emb = model.get_input_embeddings()

    def hook(module, inputs, output):
        if module.training:
            mag = alpha / math.sqrt(output.shape[1] * output.shape[2])
            return output + torch.zeros_like(output).uniform_(-mag, mag)
        return output

    emb.register_forward_hook(hook)


# ================================================================== loss

#: PEFT adapter name under which run_training loads cfg.anchor_checkpoint
#: (the "default" adapter is the student being trained).
ANCHOR_ADAPTER = "anchor"


def _base_model_logits(model: Any, model_inputs: dict,
                       logits_to_keep: int = 0,
                       teacher: str = "base") -> Any:
    """Teacher forward for the KD losses. Forced to eval mode for the
    duration so the NEFTune hook and dropout cannot perturb the teacher.

    ``teacher="base"`` (the "kd" loss): the frozen base model's logits via
    PEFT's ``disable_adapter()`` (bypasses BOTH the LoRA deltas and the
    modules_to_save projector copy -- VERIFY the projector part on the
    remote box, see TO_TEST.md).

    ``teacher="anchor"`` (the "kd_anchor" loss): the PARENT checkpoint's
    logits via the frozen second PEFT adapter run_training loaded from
    cfg.anchor_checkpoint (``set_adapter(ANCHOR_ADAPTER)``, restored to the
    student adapter in a finally). When no anchor adapter is loaded -- an
    epoch-1-from-base run -- it deliberately falls back to the base
    teacher, because the base IS that epoch's parent (same semantics, not
    a fuzzy fallback).

    ``logits_to_keep``: only project the LAST k positions to vocab space
    (0 = all, the HF convention). weighted_loss always passes the tail it
    needs -- full-sequence teacher logits are what OOM'd the 2026-07-31
    overnight run (VRAM rule 1 in weighted_loss's docstring)."""
    import torch

    if teacher not in ("base", "anchor"):
        raise ValueError(f"_base_model_logits: bad teacher {teacher!r}")
    use_anchor = (teacher == "anchor"
                  and ANCHOR_ADAPTER in getattr(model, "peft_config", {}))

    from neural_net.coord_embed import muted_coord_embed

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            with muted_coord_embed():
                if use_anchor:
                    try:
                        model.set_adapter(ANCHOR_ADAPTER)
                        out = model(**model_inputs,
                                    logits_to_keep=logits_to_keep)
                    finally:
                        model.set_adapter("default")
                else:
                    with model.disable_adapter():
                        out = model(**model_inputs,
                                    logits_to_keep=logits_to_keep)
    finally:
        if was_training:
            model.train()
    return out.logits


def _unwrap_base(model: Any) -> Any:
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def final_logit_softcap(model: Any) -> float | None:
    """Gemma's post-lm_head tanh cap, or None if the config disables it.

    A Gemma model with no such attribute is a hard error -- guessing the
    formula would silently shift KD targets.
    """
    inner = _unwrap_base(model)
    cfg = getattr(inner, "config", None)
    if cfg is None:
        raise RuntimeError(f"{type(inner)} has no config")
    found = False
    cap: float | None = None
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is None or not hasattr(obj, "final_logit_softcapping"):
            continue
        found = True
        raw = getattr(obj, "final_logit_softcapping")
        cap = None if raw is None else float(raw)
        break
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    if (not found) and "gemma" in model_type:
        raise RuntimeError(
            f"Gemma config {type(cfg).__name__} has no "
            "final_logit_softcapping -- chunked KD cannot copy the "
            "model's logit transform"
        )
    return cap


def apply_lm_head_chunked(
    model: Any, hidden: Any, chunk: int
) -> Any:
    """Project hidden states through ``lm_head`` + Gemma softcap, in chunks.

    ``hidden`` is ``[N, d]`` (already gathered) or ``[B, T, d]``. Never
    materializes a full ``[B, T, vocab]`` tensor.
    """
    import torch

    if chunk < 1:
        raise ValueError(f"kd_lm_head_chunk must be >= 1, got {chunk}")
    inner = _unwrap_base(model)
    if not hasattr(inner, "lm_head"):
        raise RuntimeError(
            f"{type(inner).__name__} has no lm_head -- cannot chunk KD"
        )
    head = inner.lm_head
    cap = final_logit_softcap(model)

    def _proj(h: Any) -> Any:
        logits = head(h)
        if cap is not None:
            logits = cap * torch.tanh(logits / cap)
        return logits

    if hidden.dim() == 2:
        if hidden.shape[0] <= chunk:
            return _proj(hidden)
        pieces = [
            _proj(hidden[s:s + chunk])
            for s in range(0, hidden.shape[0], chunk)
        ]
        return torch.cat(pieces, dim=0)
    if hidden.dim() != 3:
        raise ValueError(f"apply_lm_head_chunked: bad hidden dim {hidden.dim()}")
    b, t, d = hidden.shape
    return apply_lm_head_chunked(model, hidden.reshape(b * t, d), chunk).view(
        b, t, -1
    )


def _forward_last_hidden(
    model: Any, model_inputs: dict, logits_to_keep: int = 1
) -> Any:
    """One backbone forward; return last hidden ``[B, T, d]``.

    Still passes ``logits_to_keep=1`` so the model's own lm_head only
    projects one position (tiny). The KD path then re-projects the
    gathered tail hidden through :func:`apply_lm_head_chunked`.
    """
    out = model(
        **model_inputs,
        output_hidden_states=True,
        logits_to_keep=logits_to_keep,
    )
    hs = getattr(out, "hidden_states", None)
    if not hs:
        raise RuntimeError(
            f"{type(model).__name__} returned no hidden_states "
            "(output_hidden_states ignored?)"
        )
    return hs[-1]


@dataclass
class PrefixKVRuntime:
    """Resident train-time prefix cache for the teacher (eval) forward.

    The student stays on a checkpointed full sequence -- see
    TrainConfig.prefix_kv_refresh_steps. Kill switch: GS_TRAIN_PREFIX_KV=0.
    """

    cache: Any = None
    key: str | None = None
    prefix_len: int = 0
    opt_steps: int = 0


def _same_prefix_ids(input_ids: Any, prefix_len: int) -> bool:
    if prefix_len <= 0 or prefix_len >= int(input_ids.shape[1]):
        return False
    pref = input_ids[:, :prefix_len]
    return bool((pref == pref[:1]).all().item())


def expand_train_kv(cache: Any, batch_size: int) -> Any:
    from agent.model import expand_kv_cache
    return expand_kv_cache(cache, batch_size)


def _teacher_hidden(
    model: Any, model_inputs: dict, teacher: str = "base"
) -> Any:
    """Teacher last-hidden, same adapter switching as ``_base_model_logits``."""
    import torch

    if teacher not in ("base", "anchor"):
        raise ValueError(f"_teacher_hidden: bad teacher {teacher!r}")
    use_anchor = (teacher == "anchor"
                  and ANCHOR_ADAPTER in getattr(model, "peft_config", {}))
    from neural_net.coord_embed import muted_coord_embed

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            with muted_coord_embed():
                if use_anchor:
                    try:
                        model.set_adapter(ANCHOR_ADAPTER)
                        hidden = _forward_last_hidden(model, model_inputs)
                    finally:
                        model.set_adapter("default")
                else:
                    with model.disable_adapter():
                        hidden = _forward_last_hidden(model, model_inputs)
    finally:
        if was_training:
            model.train()
    return hidden


def _ensure_prefix_cache(
    model: Any,
    model_inputs: dict,
    prefix_kv: PrefixKVRuntime,
    prefix_len: int,
    prefix_hash: str,
) -> None:
    """B=1 no_grad prefix forward; reuse inside a grad_accum window."""
    import torch

    if (prefix_kv.cache is not None
            and prefix_kv.key == prefix_hash
            and prefix_kv.prefix_len == prefix_len):
        return
    ids = model_inputs["input_ids"][:1, :prefix_len]
    mask = model_inputs["attention_mask"][:1, :prefix_len]
    pref: dict[str, Any] = {
        "input_ids": ids,
        "attention_mask": mask,
        "position_ids": (mask.long().cumsum(-1) - 1).clamp(min=0),
    }
    # Text-only prefix: drop pixel_values so the cached forward cannot
    # claim image tokens it does not have.
    prev = getattr(model.config, "use_cache", False)
    was_training = model.training
    model.config.use_cache = True
    model.eval()
    try:
        with torch.no_grad():
            out = model(**pref, use_cache=True, logits_to_keep=1)
    finally:
        model.config.use_cache = prev
        if was_training:
            model.train()
    cache = out.past_key_values
    if cache is None:
        raise RuntimeError(
            "train prefix-kv: prefix forward returned no past_key_values"
        )
    prefix_kv.cache = cache
    prefix_kv.key = prefix_hash
    prefix_kv.prefix_len = prefix_len
    logger.info(
        "train prefix-kv: cached P=%d hash=%s", prefix_len, prefix_hash[:12]
    )


def _suffix_inputs_with_cache(
    model_inputs: dict,
    prefix_kv: PrefixKVRuntime,
    prefix_len: int,
) -> dict:
    """Suffix tensors + expanded past_key_values for the student/teacher."""
    import torch

    if prefix_kv.cache is None:
        raise RuntimeError("train prefix-kv: cache missing after ensure")
    ids = model_inputs["input_ids"]
    bsz = int(ids.shape[0])
    seq = int(ids.shape[1])
    suf: dict[str, Any] = {}
    for k, v in model_inputs.items():
        if (isinstance(v, torch.Tensor) and v.dim() == 2
                and v.shape[0] == bsz and v.shape[1] == seq):
            if k == "attention_mask":
                continue
            suf[k] = v[:, prefix_len:]
        else:
            suf[k] = v
    suf_len = seq - prefix_len
    suf["position_ids"] = torch.arange(
        prefix_len, prefix_len + suf_len, device=ids.device,
    ).unsqueeze(0).expand(bsz, -1)
    # HF wants attention over past + new.
    suf["attention_mask"] = model_inputs["attention_mask"]
    suf["past_key_values"] = expand_train_kv(prefix_kv.cache, bsz)
    return suf


def weighted_loss(model: Any, model_inputs: dict, weights: Any,
                  loss_kind: str = "ce", return_per_example: bool = False,
                  example_weight: Any = None,
                  prefix_kv: PrefixKVRuntime | None = None,
                  prefix_len: int = 0,
                  prefix_hash: str = "",
                  kd_chunk: int = 1024):
    """Per-token weighted loss over one collated micro-batch.

    Each example is normalized by ITS OWN sum of ABSOLUTE weights (so
    plain-SFT and annotated examples arrive at comparable gradient scale,
    and long examples don't dominate), then the batch is the mean over
    examples. Key consequence, used throughout the trainer: a micro-batch
    of B is EXACTLY equivalent to B batch-1 passes averaged -- padding
    positions carry weight 0 and vanish, so batch composition can never
    change results, only memory and speed.

    SHAPE VS SCALE (2026-08-05 -- the fix for a real bug). The per-example
    normalization above makes the loss SCALE-INVARIANT in the span
    weights: sum(c*w*CE)/sum(|c*w|) == sum(w*CE)/sum(|w|), so a uniform
    reward multiplier on a reply's weights cancels out (only the
    terminator's fixed 1.0 stopped it from cancelling EXACTLY: for a
    ~100-token reply a x0.1 "downweight" changed the gradient by ~8%, not
    10x). Every aug4 reward knob -- rating base, novelty decay, action
    balance, win boost -- rode the span weights and was therefore a
    near-no-op: the run cloned its corpus at full uniform strength.
    Hence the split: span ``weights`` carry only WITHIN-reply shape
    (which tokens, relative emphasis, sign); ``example_weight`` ([B],
    from TrainingExample.example_weight via the collator) carries "how
    much this example matters" and is applied AFTER normalization:
    ``loss = (example_weight * per_example).mean()``. The RETURNED
    ``per_example`` stays UNSCALED -- held-out eval and per-source loss
    logging measure model quality, not reward bookkeeping, and must stay
    comparable across epochs. ``example_weight=None`` means all-ones.

    NEGATIVE WEIGHTS (CE only) are BOUNDED UNLIKELIHOOD, never negative
    CE. A ``w < 0`` position contributes ``|w| * -log(1 - p(label))``:
    pushing the label's probability DOWN reduces the loss toward 0 with a
    VANISHING gradient as p -> 0 -- a well with a floor. Computed as
    ``-log(-expm1(-CE))`` so the p ~ 1 end (confident bad tokens, the
    whole point of the branch) keeps an exact loss and live gradient in
    fp32 -- the naive ``exp`` + clamp form went gradient-dead there (the
    2026-08-05 sweep, item 3). Negative-weight
    CE (``w * -log p``) is the opposite: unbounded below with a GROWING
    gradient as p -> 0, and the cheapest descent direction is to destroy
    the whole distribution -- that is exactly the 2026-08-01 collapse
    (loss 0.11 -> -37.5, checkpoint fled into ``<unused...>`` gibberish).
    KD kinds refuse negative weights outright (a distillation target has
    no meaningful "anti-token").

    ``loss_kind="ce"``: token cross-entropy against the example's targets.
    ``loss_kind="kd"``: soft cross-entropy against the frozen BASE model's
    distribution on the same inputs (self-distillation replay -- preserve,
    don't teach). ``loss_kind="kd_anchor"``: the same soft cross-entropy,
    teacher = the PARENT checkpoint's adapter (trust region; module
    docstring, THREE LOSS KINDS). With ``return_per_example=True`` returns
    ``(loss, per_example)``, the latter a detached [B] tensor of UNSCALED
    per-example losses (exact per-source logging from mixed batches).

    VRAM RULES. At Gemma 4's 262k vocab, ONE fp32 logit tensor for a
    batch-4 game-length sequence is ~19 GiB, so this function is written
    around four rules -- each one the fix for a real OOM (three crashes on
    2026-07-31: the overnight run, then selftest t10 twice; consolidated
    stage-10 note in TO_TEST.md):

    1. NEVER MATERIALIZE FULL-SEQUENCE LOGITS. The collator builds every
       example as prompt + target + terminator (+ right pads), so all
       weighted positions live in a trailing TAIL of the sequence; both
       forwards pass ``logits_to_keep=tail+1`` and the lm_head projects
       only that tail. The cut must happen INSIDE the model -- the OOM
       fired at Gemma's logit softcapping, before loss code could slice.
       If transformers renames the kwarg this fails loudly with TypeError;
       never silently fall back to full-sequence logits (agent/model.py
       leans on the same kwarg).
    2. TEACHER BEFORE STUDENT (kd only). The teacher forward runs first
       and is reduced to probabilities at the weighted positions, freeing
       its kept-logit tensor BEFORE the student forward builds its own
       kept logits + autograd graph. The two sides' multi-GiB tensors
       never coexist, so a KD batch peaks like a CE batch of equal shape.
    3. GATHER BY 2-D INDEX, never reshape-then-mask. For batch > 1,
       ``logits[:, :-1, :]`` is a NON-contiguous view, so a following
       ``.reshape(-1, V)`` silently COPIES the whole multi-GiB tensor
       before any mask applies. ``logits[rows, cols]`` gathers the
       weighted positions directly, no intermediate copy.
    4. LONG-TARGET SOURCES GET A SMALLER BATCH. When the target spans
       nearly the whole sequence (openthoughts), the tail IS the sequence
       and rule 1 saves nothing -- cap the micro-batch instead
       (``micro_batch_cap`` in datasets.json -> TrainingExample.batch_cap
       -> epoch_batches). Harmless by the batch-equivalence above.

    Any batch whose kept-logit tensor would still exceed ~10 GiB logs a
    WARNING with its geometry -- the early alarm for a new pathological
    source or a bad char-based length bucket (tokens != chars)."""
    import torch
    import torch.nn.functional as F

    if loss_kind not in VALID_LOSSES:
        raise ValueError(f"weighted_loss: bad loss_kind {loss_kind!r}")
    if loss_kind != "ce" and bool((weights < 0).any()):
        raise ValueError(
            f"weighted_loss: negative span weights with loss_kind="
            f"{loss_kind!r} -- unlikelihood only exists for CE targets "
            "(docstring, NEGATIVE WEIGHTS)"
        )

    input_ids = model_inputs["input_ids"]
    seq_len = int(input_ids.shape[1])
    # The tail (VRAM rule 1): everything from the batch's first weighted
    # label position to the end. Position 0 can never be trained (no logit
    # predicts it), so the search starts at 1 -- which also makes all-zero
    # rows (impossible by the collator's contract) degrade to a full-width
    # tail instead of a bogus slice.
    nz = weights[:, 1:] != 0
    first = int(nz.float().argmax(dim=1).min()) + 1 if bool(nz.any()) else 1
    tail = seq_len - first  # trailing label positions covering every weight

    # Gather indices next: they depend only on weights + input_ids, and the
    # KD teacher (below) needs them BEFORE the student forward (rule 2).
    # The model will keep tail+1 logit positions; kept position j predicts
    # tail label j (the last kept position predicts nothing and is never
    # gathered -- col_of < tail by construction).
    shift_labels = input_ids[:, -tail:]       # the tail's labels
    n_rows, n_pos = shift_labels.shape
    w = weights[:, -tail:].reshape(-1)
    mask = w != 0                             # flat over [B * tail]
    mask_idx = mask.nonzero(as_tuple=True)[0]
    row_of = mask_idx // n_pos                # owning example per position
    col_of = mask_idx % n_pos                 # position within the tail

    # Early alarm (see docstring): estimate the kept-logit tensor size.
    # Multimodal configs (Gemma 4 Unified) keep vocab_size on text_config;
    # the embedding table is the always-available fallback.
    cfg = getattr(model, "config", None)
    vocab = (getattr(cfg, "vocab_size", None)
             or getattr(getattr(cfg, "text_config", None), "vocab_size", None)
             or model.get_input_embeddings().num_embeddings)
    kept_gib = n_rows * (tail + 1) * vocab * 4 / 2 ** 30
    if kept_gib > 10.0:
        logger.warning(
            "weighted_loss: kept-logit tensor is ~%.1f GiB "
            "(batch %d x tail %d x vocab %d, fp32) -- a batch mixing "
            "short and long prompts, or very long targets, defeats the "
            "logits_to_keep saving; consider a micro_batch_cap for this "
            "source (see docstring), or check the collator's token-length "
            "bins if the mix looks wrong",
            kept_gib, n_rows, tail + 1, vocab,
        )

    from agent.speed_flags import chunked_kd_enabled, train_prefix_kv_enabled

    # Teacher (eval) may use suffix+cache. Student always gets the full
    # sequence: Gemma4Unified nulls past_key_values under checkpointing
    # + train (2026-09-09 probe). Tail gather is from the end of
    # whichever T was forwarded, so the two sides still align.
    teacher_inputs = model_inputs
    if (train_prefix_kv_enabled() and prefix_kv is not None
            and prefix_len > 0 and loss_kind in ("kd", "kd_anchor")):
        if _same_prefix_ids(input_ids, prefix_len):
            _ensure_prefix_cache(
                model, model_inputs, prefix_kv, prefix_len, prefix_hash,
            )
            teacher_inputs = _suffix_inputs_with_cache(
                model_inputs, prefix_kv, prefix_len,
            )
        else:
            logger.warning(
                "train prefix-kv: micro-batch prefixes are not identical "
                "(hash=%s P=%d) -- skipping cache this batch",
                prefix_hash or "?", prefix_len,
            )

    _use_cache = "past_key_values" in teacher_inputs
    prev_cache = getattr(model.config, "use_cache", False)
    if _use_cache:
        model.config.use_cache = True
        suf_w = int(teacher_inputs["input_ids"].shape[1])
        if suf_w < tail + 1:
            raise RuntimeError(
                f"train prefix-kv: suffix width {suf_w} < tail+1 "
                f"{tail + 1} -- weighted labels overlap the cached prefix"
            )

    teacher_probs = None
    try:
        if loss_kind in ("kd", "kd_anchor"):
            # VRAM rules 2 + 3: teacher first, gathered by 2-D index,
            # reduced to probabilities; both big teacher tensors are gone
            # before the student forward starts. "kd" distills to the
            # frozen base, "kd_anchor" to the parent checkpoint's adapter.
            teacher_name = "anchor" if loss_kind == "kd_anchor" else "base"
            if chunked_kd_enabled():
                teacher_h = _teacher_hidden(
                    model, teacher_inputs, teacher=teacher_name,
                )
                # hidden is full sequence (or suffix if prefix-KV).
                # Align gather to the TAIL of whatever was forwarded.
                if int(teacher_h.shape[1]) < tail + 1:
                    raise RuntimeError(
                        f"chunked KD: teacher hidden T="
                        f"{int(teacher_h.shape[1])} < tail+1 {tail + 1} "
                        "(logits_to_keep sliced hidden_states?)"
                    )
                th_tail = teacher_h[:, -(tail + 1):, :]
                gathered = th_tail[row_of, col_of]
                teacher = apply_lm_head_chunked(
                    model, gathered, kd_chunk
                ).float()
                del teacher_h, th_tail, gathered
                teacher_probs = F.softmax(teacher, dim=-1)
                del teacher
            else:
                teacher_logits = _base_model_logits(
                    model, teacher_inputs, logits_to_keep=tail + 1,
                    teacher=teacher_name,
                )
                teacher = teacher_logits[row_of, col_of].float()
                del teacher_logits
                teacher_probs = F.softmax(teacher, dim=-1)
                del teacher

        # Student forward: full sequence, checkpointing on. Same tail
        # (rule 1), same 2-D gather (rule 3).
        if chunked_kd_enabled() and loss_kind in ("kd", "kd_anchor"):
            hidden = _forward_last_hidden(
                model, model_inputs, logits_to_keep=1,
            )
            if int(hidden.shape[1]) < tail + 1:
                raise RuntimeError(
                    f"chunked KD: student hidden T="
                    f"{int(hidden.shape[1])} < tail+1 {tail + 1} "
                    "(logits_to_keep sliced hidden_states?)"
                )
            st_tail = hidden[:, -(tail + 1):, :]
            gathered = st_tail[row_of, col_of]
            student = apply_lm_head_chunked(model, gathered, kd_chunk).float()
            del hidden, st_tail, gathered
        else:
            out = model(**model_inputs, logits_to_keep=tail + 1)
            logits = out.logits
            del out
            student = logits[row_of, col_of].float()
    finally:
        if _use_cache:
            model.config.use_cache = prev_cache

    wm = w[mask]
    if loss_kind == "ce":
        token_loss = F.cross_entropy(
            student, shift_labels.reshape(-1)[mask], reduction="none",
        )
        neg = wm < 0
        if bool(neg.any()):
            # Bounded unlikelihood on negative-weight positions
            # (docstring, NEGATIVE WEIGHTS): -log(1 - p) with p = exp(-CE),
            # computed as -log(-expm1(-CE)). The naive exp-then-log1p form
            # loses 1-p to fp32 rounding near p = 1 (exp(-CE) rounds INTO
            # 1.0, gradients turn to noise, and its safety clamp cut the
            # graph -- gradient-dead exactly on the confident bad tokens
            # this branch exists to suppress); expm1 keeps 1 - e^-CE exact
            # however small CE gets. The min-clamp sits at the fp32 noise
            # floor of CE itself, bounding the loss at ~13.8 nats; as
            # p -> 0 both loss and gradient still vanish (the floor of
            # the well).
            token_loss = token_loss.clone()
            token_loss[neg] = -torch.log(
                -torch.expm1(-token_loss[neg].clamp(min=1e-6))
            )
    else:
        token_loss = -(teacher_probs
                       * F.log_softmax(student, dim=-1)).sum(dim=-1)

    zeros = torch.zeros(n_rows, dtype=token_loss.dtype,
                        device=token_loss.device)
    # out-of-place index_add keeps the autograd path to token_loss clean.
    # |w| in the numerator too: negative positions already carry the
    # unlikelihood loss, so their magnitude is their emphasis -- a signed
    # numerator would flip them back into the unbounded objective.
    numer = zeros.index_add(0, row_of, token_loss * wm.abs())
    denom = zeros.index_add(0, row_of, wm.abs())
    per_example = numer / denom.clamp(min=1e-8)
    if example_weight is not None:
        scale = example_weight.to(per_example.device, per_example.dtype)
        loss = (scale * per_example).mean()
    else:
        loss = per_example.mean()
    if return_per_example:
        return loss, per_example.detach()
    return loss


# ============================================================== eval hooks

@dataclass
class TrainContext:
    """What an eval hook gets to work with: enough to score held-out loss
    (model + collator) AND to generate (model + processor + adapter), so
    exact-match probes (training/probes.py) plug in with the same
    ``hook(ctx) -> dict[str, float]`` signature."""

    model: Any
    processor: Any
    adapter: Any        #: agent.model FamilyAdapter for this architecture
    collator: Collator
    device: str


class _ConsecutiveRollbackStop(Exception):
    """Raised by the guard when hard regressions trigger rollbacks at two
    CONSECUTIVE evals -- a structural regression the run cannot train its
    way out of (rollback restores weights, not the data/LR position).
    run_training catches it and ends the run early with a normal ``done``
    event, standing behind ``last_good_checkpoint``. Args: the metric
    names that fired."""


@dataclass
class MetricGuard:
    """Guard one eval metric with TWO regression tiers (rationale in the
    module docstring, ROLLBACK): SOFT = worse than the best seen by more
    than ``rel_tolerance`` (relative) -- warn only; HARD = worse than the
    best seen by a factor of ``hard_multiplier``, OR past the absolute
    ``ceiling`` when one is set (for lower-is-better metrics the ceiling
    is an upper bound; for higher-is-better it acts as a floor) -- this is
    the tier that triggers rollback/abort. The trainer escalates a
    persistent soft streak to hard on its own (``soft_streak_limit``).
    The ceiling is checked UNCONDITIONALLY, before best-tracking
    (:meth:`ceiling_breached`): a value past the bound fires even when it
    "improves" on the best seen or is the first observation ever.

    ``relative=False`` (CEILING-ONLY MODE) exists for DRIFT METERS: a
    KD-anchor held-out loss starts at its minimum possible value (teacher
    entropy, because student == teacher at step 0) and can ONLY go up as
    the model learns -- that is what it measures. Best-ever is therefore
    pinned at the step-0 floor forever, and "2x best" means "at most one
    entropy's worth of drift for the whole run": a straitjacket, not a
    catastrophe bound. (2026-08-04 retest: this exact guard hard-rolled
    train1 back to base at 0.15 nats/token of drift -- comfortably inside
    the healthy RLHF band -- discarding a step-200 checkpoint with
    navigation exact-match 0.91.) In ceiling-only mode the soft tier is
    off and hard fires only past the source-declared absolute ceiling.

    ``warn_only=True`` keeps ALL of the detection (relative and/or
    ceiling, unchanged thresholds and reference) but strips the guard of
    rollback/abort authority: the trainer logs a loud DRIFT WARNING and
    moves on. For the manifest KD replay sources, whose 2x-over-step-0-
    entropy trigger is a perfectly good "drift is getting notable" alarm
    but a terrible reason to discard a run (2026-08-05: it discarded two
    epochs -- the aug4 postmortem in TRAINING_OVERVIEW.md)."""

    metric: str
    higher_is_better: bool
    rel_tolerance: float
    hard_multiplier: float = 2.0
    ceiling: float | None = None
    #: False = ceiling-only drift meter (see class docstring); the
    #: best-ever multiplier and the soft tier are both skipped.
    relative: bool = True
    #: True = detection only; a would-be hard regression is demoted to a
    #: WARNING log + drift_warning event, never rollback/abort.
    warn_only: bool = False

    def is_soft_regression(self, value: float, best: float) -> bool:
        if not self.relative:
            return False
        if self.higher_is_better:
            return value < best * (1.0 - self.rel_tolerance)
        return value > best * (1.0 + self.rel_tolerance)

    def ceiling_breached(self, value: float) -> bool:
        """The absolute catastrophe bound alone (for higher-is-better
        metrics the ceiling acts as a floor). Checked UNCONDITIONALLY by
        run_hooks_and_guard, before best-tracking: an improving or
        first-ever value past the bound must fire too (e.g. a run resumed
        from an already-damaged checkpoint that declines slowly) -- until
        2026-08-05 the improvement short-circuit silently swallowed it."""
        if self.ceiling is None:
            return False
        if self.higher_is_better:
            return value < self.ceiling
        return value > self.ceiling

    def is_hard_regression(self, value: float, best: float) -> bool:
        if self.ceiling_breached(value):
            return True
        if self.higher_is_better:
            return self.relative and value < best / self.hard_multiplier
        return self.relative and value > best * self.hard_multiplier

    def is_improvement(self, value: float, best: float | None) -> bool:
        if best is None:
            return True
        return value > best if self.higher_is_better else value < best


class HeldOutLossHook:
    """Mean per-example normalized loss on a reserved slice of the training
    data, reported overall AND per source (``heldout_loss/<source>``) so
    every dataset is tracked -- and guarded -- individually. Each example is
    scored with ITS OWN loss kind, so for KD sources the held-out KD loss is
    exactly the drift-from-base early-warning metric. Task-level probes
    (exact-match accuracy etc., training/probes.py) plug in beside it as
    more callables with the same signature."""

    name = "heldout_loss"

    def __init__(self, examples: list[TrainingExample],
                 micro_batch: int = 1):
        self.examples = examples
        self.micro_batch = max(1, micro_batch)

    def __call__(self, ctx: TrainContext) -> dict[str, float]:
        import torch

        if not self.examples:
            return {}
        model = ctx.model
        was_training = model.training
        model.eval()
        per_src_sum: dict[str, float] = {}
        per_src_n: dict[str, int] = {}
        # Same bucketed batching as training (weighted_loss normalizes each
        # row by its own |w| sum, so batching changes NO per-example value);
        # the fixed rng only orders the batches, which we don't care about.
        batches = epoch_batches(self.examples, self.micro_batch,
                                random.Random(0))
        with torch.no_grad():
            for exs in batches:
                built = ctx.collator.build_batch(exs)
                # DELIBERATELY no example_weight here: held-out loss is a
                # model-quality metric and must stay comparable across
                # epochs regardless of reward bookkeeping (weighted_loss,
                # SHAPE VS SCALE). per_example is unscaled by contract.
                _, per_example = weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind=exs[0].loss, return_per_example=True,
                )
                for ex, lv in zip(exs, per_example.tolist()):
                    per_src_sum[ex.source] = per_src_sum.get(ex.source, 0.0) + lv
                    per_src_n[ex.source] = per_src_n.get(ex.source, 0) + 1
        if was_training:
            model.train()
        metrics = {
            self.name: sum(per_src_sum.values()) / len(self.examples),
        }
        for src in sorted(per_src_sum):
            metrics[f"{self.name}/{src}"] = per_src_sum[src] / per_src_n[src]
        return metrics


# ============================================================ checkpointing

def save_checkpoint(model: Any, ckpt_dir: Path, meta: dict,
                    tlog: TrainLogger) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)  # adapter + modules_to_save (projector)
    (ckpt_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    tlog.event("checkpoint_saved", path=str(ckpt_dir), **{
        k: meta.get(k) for k in ("step", "epoch")
    })
    return ckpt_dir


def load_adapter_state(model: Any, ckpt_dir: Path) -> None:
    """Load a saved adapter state (LoRA + modules_to_save) into a live PEFT
    model -- used both by --resume-checkpoint and by rollback."""
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights_file = ckpt_dir / "adapter_model.safetensors"
    if not weights_file.is_file():
        raise FileNotFoundError(
            f"no adapter_model.safetensors under {ckpt_dir} -- not a "
            "checkpoint produced by train.py / PEFT save_pretrained"
        )
    state = load_file(str(weights_file))
    result = set_peft_model_state_dict(model, state)
    unexpected = getattr(result, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(
            f"adapter state from {ckpt_dir} has unexpected keys "
            f"(architecture mismatch?): {sorted(unexpected)[:8]} ..."
        )


# ============================================================== the trainer

def materialize(
    sources: list[DataSource],
    cfg: "TrainConfig | None" = None,
    *,
    processor: Any = None,
    image_soft_tokens: int = 0,
    max_example_tokens: int = 0,
    max_example_tokens_analyst: int = 0,
) -> dict[str, list[TrainingExample]]:
    """Load every source into memory. Token-fence oversized rows (encode
    first) with a per-source WARNING count -- never silent truncation.

    ``processor`` + ``image_soft_tokens`` are required when a cap is
    active (or always, so ``n_tokens`` / ``prefix_hash`` are set).
    """
    from training.token_fence import (
        count_example_tokens,
        count_prefix_tokens,
        system_prefix_hash,
    )

    if cfg is not None:
        max_example_tokens = cfg.max_example_tokens
        max_example_tokens_analyst = cfg.max_example_tokens_analyst
    tokenizer = getattr(processor, "tokenizer", processor) if processor else None
    if processor is None or tokenizer is None:
        raise ValueError(
            "materialize: processor is required (token fence is encode-first)"
        )
    if image_soft_tokens < 1:
        raise ValueError(
            f"materialize: image_soft_tokens must be measured (>=1), "
            f"got {image_soft_tokens}"
        )

    by_source: dict[str, list[TrainingExample]] = {}
    for src in sources:
        exs = list(src.examples())
        for ex in exs:
            ex.n_tokens = count_example_tokens(
                ex, tokenizer, processor, image_soft_tokens,
            )
            ex.prefix_hash = system_prefix_hash(ex.messages)
            ex.prefix_n_tokens = count_prefix_tokens(
                ex.messages, tokenizer, processor,
            )
            if ex.n_tokens < 1:
                raise RuntimeError(
                    f"materialize: {src.name} example tokenized to "
                    f"{ex.n_tokens} tokens -- fence count is broken"
                )
        cap = (max_example_tokens_analyst
               if src.name.startswith("analyst")
               else max_example_tokens)
        if cap > 0:
            kept = [ex for ex in exs if ex.n_tokens <= cap]
            if len(kept) < len(exs):
                logger.warning(
                    "source %s: DROPPED %d/%d example(s) over "
                    "max_example_tokens=%d (longest kept would have been "
                    "token-fenced; chars are not a proxy)",
                    src.name, len(exs) - len(kept), len(exs), cap,
                )
            exs = kept
        if not exs:
            raise ValueError(f"data source {src.name!r} yielded no examples")
        by_source[src.name] = exs
        logger.info("source %-24s %6d examples  (weight %.2f)",
                    src.name, len(exs), src.weight)
    return by_source


def epoch_order(by_source: dict[str, list[TrainingExample]],
                weights: dict[str, float], rng: random.Random,
                ) -> list[TrainingExample]:
    """One epoch's example order: each source contributes ~weight x its size
    (sampled with replacement when weight > 1, without when <= 1), then the
    union is shuffled so sources interleave within the epoch."""
    order: list[TrainingExample] = []
    for name, exs in by_source.items():
        w = weights.get(name, 1.0)
        n = max(1, round(w * len(exs)))
        if n <= len(exs):
            order.extend(rng.sample(exs, n))
        else:
            order.extend(rng.choices(exs, k=n))
    rng.shuffle(order)
    return order


def _batch_bucket_key(ex: TrainingExample) -> tuple:
    """Examples may share a micro-batch iff these match: loss kind (KD needs
    the extra teacher forward), batch_cap, image count, token-length bin,
    and system-prefix hash (train prefix-KV expands one B=1 cache to B)."""
    n_images = sum(
        1
        for m in ex.messages
        for part in (m.get("content") or [])
        if isinstance(part, dict) and part.get("type") == "image"
    )
    if ex.n_tokens is None:
        raise RuntimeError(
            "TrainingExample.n_tokens is unset -- materialize must "
            "count tokens before epoch_batches (chars are not a proxy)"
        )
    n_tok = int(ex.n_tokens)
    length_bin, edge = 0, 512
    while n_tok > edge:
        edge = int(edge * 1.5)
        length_bin += 1
    return (ex.loss, ex.batch_cap, n_images, length_bin, ex.prefix_hash)


def epoch_batches(order: list[TrainingExample], micro_batch: int,
                  rng: random.Random) -> list[list[TrainingExample]]:
    """Group an epoch's example order into micro-batches: fill buckets
    (:func:`_batch_bucket_key`) in order, emit a batch whenever one fills,
    flush remainders as short batches, then shuffle the batch list so
    sources and buckets interleave. Bucket remainders make the micro-batch
    count slightly larger than the per-source ``ceil(n / cap)`` sum inside
    :func:`estimate_steps_per_epoch`; leftover optimizer steps run at the
    LR floor (the cosine progress clamp).

    An example's ``batch_cap`` lowers the fill limit for its bucket
    (batch_cap is part of the bucket key, so a bucket is cap-homogeneous):
    long-target KD sources ride in smaller batches to bound the kept-logit
    tensor in weighted_loss."""
    if micro_batch <= 1:
        return [[ex] for ex in order]
    buckets: dict[tuple, list[TrainingExample]] = {}
    batches: list[list[TrainingExample]] = []
    for ex in order:
        bucket = buckets.setdefault(_batch_bucket_key(ex), [])
        bucket.append(ex)
        if len(bucket) >= min(micro_batch, ex.batch_cap or micro_batch):
            batches.append(bucket.copy())
            bucket.clear()
    for bucket in buckets.values():
        if bucket:
            batches.append(bucket.copy())
    rng.shuffle(batches)
    return batches


def _source_fill_limit(exs: list[TrainingExample], micro_batch: int) -> int:
    """Tightest per-example fill limit in ``exs`` (batch_cap or micro_batch)."""
    if not exs:
        return micro_batch
    return max(1, min(min(micro_batch, ex.batch_cap or micro_batch)
                      for ex in exs))


def estimate_steps_per_epoch(
    by_source: dict[str, list[TrainingExample]],
    src_weights: dict[str, float],
    micro_batch: int,
    grad_accum: int,
) -> int:
    """Lower-bound optimizer steps in one epoch.

    Each source packs at ``min(micro_batch, that source's batch_cap or
    micro_batch)``. Batch counts are summed, then divided by
    ``grad_accum``. Still slightly low versus :func:`epoch_batches`
    (bucket remainders add short batches); the cosine clamp holds those
    leftover steps at the LR floor.
    """
    mb = max(1, int(micro_batch))
    ga = max(1, int(grad_accum))
    n_batches = 0
    for name, exs in by_source.items():
        n = max(1, round(src_weights.get(name, 1.0) * len(exs)))
        n_batches += math.ceil(n / _source_fill_limit(exs, mb))
    return math.ceil(n_batches / ga)


def _clamp_cosine_scheduler(scheduler: Any, num_training_steps: int) -> Any:
    """Pin cosine_with_min_lr at the floor after ``num_training_steps``.

    HuggingFace's lambda lets ``progress`` exceed 1.0, which walks the
    cosine back up toward the peak. Extra ``scheduler.step()`` calls
    (bucket-remainder batches past the estimate) must stay at
    ``lr_floor * peak``.
    """
    lambdas = getattr(scheduler, "lr_lambdas", None)
    if not lambdas:
        raise RuntimeError(
            "cosine scheduler has no lr_lambdas; cannot clamp progress"
        )
    cap = int(num_training_steps)
    scheduler.lr_lambdas = [
        (lambda step, _fn=fn, _cap=cap: _fn(min(int(step), _cap)))
        for fn in lambdas
    ]
    return scheduler


def pack_prefix_windows(
    batches: list[list[TrainingExample]],
    grad_accum: int,
    rng: random.Random,
) -> list[list[TrainingExample]]:
    """Group micro-batches into optimizer windows that share a prefix hash.

    Each window of ``grad_accum`` batches can reuse one prefix KV (weights
    unchanged until the optimizer step). Remainders stay hash-homogeneous
    but shorter than ``grad_accum``. Windows are shuffled so one prefix
    does not occupy a long contiguous stretch of the epoch.

    This makes each optimizer step source-homogeneous -- a training-
    dynamics change, not just a speed change. See TrainConfig.
    """
    if grad_accum <= 1 or not batches:
        return batches
    by_h: dict[str, list[list[TrainingExample]]] = {}
    for b in batches:
        by_h.setdefault(b[0].prefix_hash, []).append(b)
    windows: list[list[list[TrainingExample]]] = []
    tails: list[list[list[TrainingExample]]] = []
    for group in by_h.values():
        i = 0
        while i + grad_accum <= len(group):
            windows.append(group[i:i + grad_accum])
            i += grad_accum
        if i < len(group):
            tails.append(group[i:])
    rng.shuffle(windows)
    rng.shuffle(tails)
    out: list[list[TrainingExample]] = []
    for w in windows:
        out.extend(w)
    for t in tails:
        out.extend(t)
    return out


def run_training(
    sources: list[DataSource],
    cfg: TrainConfig,
    extra_hooks: list[Callable[[TrainContext], dict[str, float]]] | None = None,
    extra_guards: dict[str, MetricGuard] | None = None,
) -> int:
    """The generic loop: train ``cfg.architecture`` on ``sources`` per
    ``cfg``. This is the ONLY entry point -- the CLI and every run script
    end up here. ``extra_hooks`` run beside the built-in held-out-loss hook
    after every save (see :class:`TrainContext`); ``extra_guards`` map
    metric names to :class:`MetricGuard` for the regression machinery
    (probes from training/probes.py arrive through these two)."""
    import torch
    from agent.config import CONFIG
    from agent.model import ADAPTERS, spec_for

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    architecture = cfg.architecture or CONFIG.model_key
    spec = spec_for(architecture)
    tlog = TrainLogger(cfg.label)
    logger.info("run dir: %s", tlog.run_dir)

    # ------------------------------------------------------------- data
    import tempfile

    from PIL import Image
    from transformers import AutoProcessor

    from training.token_fence import measure_image_soft_tokens

    fence_proc = AutoProcessor.from_pretrained(
        spec.hf_id,
        token=CONFIG.hf_token,
        trust_remote_code=spec.trust_remote_code,
    )
    with tempfile.TemporaryDirectory(prefix="token_fence_") as _td:
        _img = Path(_td) / "measure.png"
        Image.new("RGB", (32, 32), (18, 18, 18)).save(_img)
        image_soft = measure_image_soft_tokens(fence_proc, str(_img))
    by_source = materialize(
        sources, cfg, processor=fence_proc, image_soft_tokens=image_soft,
    )
    src_weights = {s.name: s.weight for s in sources}

    # Held-out slice: a fixed fraction, drawn proportionally from every
    # source, removed from training entirely -- capped per source, because
    # the fraction is of the materialized pool and every held-out example is
    # a full forward pass at each save.
    holdout: list[TrainingExample] = []
    if cfg.holdout_fraction > 0:
        for name, exs in by_source.items():
            rng.shuffle(exs)
            n_hold = max(1, int(len(exs) * cfg.holdout_fraction))
            if cfg.holdout_cap > 0:
                n_hold = min(n_hold, cfg.holdout_cap)
            holdout.extend(exs[:n_hold])
            by_source[name] = exs[n_hold:]
            if not by_source[name]:
                # Without this, the crash is a bare IndexError from
                # random.choices([]) deep inside epoch_order.
                raise ValueError(
                    f"source {name!r}: the held-out split consumed all "
                    f"{n_hold} example(s), leaving nothing to train on -- "
                    "shrink --holdout-fraction or grow the corpus"
                )
    n_train = sum(len(v) for v in by_source.values())
    logger.info("train examples: %d   held out: %d", n_train, len(holdout))

    # ------------------------------------------------------------ model
    model, processor, lora_targets, projector = build_model(
        spec, cfg, CONFIG.hf_token
    )
    attach_neftune(model, cfg.neftune_alpha)
    tokenizer = getattr(processor, "tokenizer", processor)
    terminator = resolve_terminator_id(model, tokenizer)
    collator = Collator(
        processor, ADAPTERS[spec.family], terminator,
        compute_dtype=torch.bfloat16, device=cfg.device,
    )

    ckpt_root = Path(CONFIG.weights_dir) / spec.key
    if cfg.resume_checkpoint:
        resume_dir = ckpt_root / cfg.resume_checkpoint
        load_adapter_state(model, resume_dir)
        tlog.event("resumed_from", path=str(resume_dir))
    if cfg.anchor_checkpoint:
        # Frozen teacher for "kd_anchor" examples: the parent checkpoint as
        # a SECOND named PEFT adapter (~360 MB; is_trainable=False keeps
        # every anchor param out of the optimizer). _base_model_logits
        # switches to it for the teacher forward only. A load failure here
        # is a hard error -- a trust region that silently anchors to the
        # wrong weights is worse than no run.
        anchor_dir = ckpt_root / cfg.anchor_checkpoint
        if not (anchor_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"anchor_checkpoint {cfg.anchor_checkpoint!r}: no adapter "
                f"under {anchor_dir}"
            )
        model.load_adapter(str(anchor_dir), adapter_name=ANCHOR_ADAPTER,
                           is_trainable=False)
        model.set_adapter("default")  # the student stays the active adapter
        tlog.event("anchor_loaded", path=str(anchor_dir))

    # -------------------------------------------------------- optimizer
    import bitsandbytes as bnb
    from transformers import get_scheduler

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(
        params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    # Estimate from per-source batch_cap, not a global ceil(n / micro_batch).
    # Bucket remainders in epoch_batches still add a few extra batches
    # (at most one per bucket); the cosine clamp holds those leftover
    # steps at the LR floor instead of walking LR back up.
    steps_per_epoch = estimate_steps_per_epoch(
        by_source, src_weights, cfg.micro_batch, cfg.grad_accum,
    )
    total_steps = cfg.max_steps or (cfg.epochs * steps_per_epoch)
    if cfg.scheduler == "cosine":
        scheduler = get_scheduler(
            "cosine_with_min_lr", optimizer,
            num_warmup_steps=int(total_steps * cfg.warmup_ratio),
            num_training_steps=total_steps,
            scheduler_specific_kwargs={"min_lr_rate": cfg.lr_floor},
        )
        _clamp_cosine_scheduler(scheduler, total_steps)
    else:
        scheduler = get_scheduler(
            "constant_with_warmup", optimizer,
            num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        )

    # -------------------------------------------------------- hooks/guards
    ctx = TrainContext(
        model=model, processor=processor, adapter=ADAPTERS[spec.family],
        collator=collator, device=cfg.device,
    )
    eval_hooks: list[Callable[[TrainContext], dict[str, float]]] = []
    if holdout:
        eval_hooks.append(HeldOutLossHook(holdout,
                                          micro_batch=cfg.micro_batch))
    eval_hooks.extend(extra_hooks or [])
    # Overall held-out loss + one guard PER SOURCE (for KD sources the
    # per-source held-out KD loss is the drift-from-base measure), then any
    # run-script guards (probes) on top. A source that declares its own
    # absolute catastrophe bound (DataSource.guard_ceiling -- e.g. the
    # analyst anchor's 5.0) gets it wired into its guard here; anchor-style
    # sources also set guard_relative=False so their guard is ceiling-only
    # (drift meters can only rise from their step-0 floor -- MetricGuard),
    # and KD replay sources set guard_warn_only=True so theirs never has
    # rollback authority at all (2026-08-05 -- MetricGuard docstring).
    ceilings = {s.name: s.guard_ceiling for s in sources}
    relatives = {s.name: s.guard_relative for s in sources}
    warn_onlys = {s.name: s.guard_warn_only for s in sources}
    guards = {
        "heldout_loss": MetricGuard(
            "heldout_loss", higher_is_better=False,
            rel_tolerance=cfg.regression_tolerance,
            hard_multiplier=cfg.hard_multiplier,
        ),
    }
    for src_name in by_source:
        metric = f"heldout_loss/{src_name}"
        guards[metric] = MetricGuard(
            metric, higher_is_better=False,
            rel_tolerance=cfg.regression_tolerance,
            hard_multiplier=cfg.hard_multiplier,
            ceiling=ceilings.get(src_name),
            relative=relatives.get(src_name, True),
            warn_only=warn_onlys.get(src_name, False),
        )
    guards.update(extra_guards or {})
    best_metrics: dict[str, float] = {}
    #: Rollback target: the newest checkpoint whose eval showed NO hard or
    #: escalated regression. NOT "the checkpoint where some metric peaked"
    #: -- the 2026-08-01 collapse rolled back onto its own regressed save
    #: because the old code promoted the target on ANY improving metric.
    last_good_ckpt: Path | None = None

    tlog.write_config({
        **dataclasses.asdict(cfg),
        "architecture_resolved": architecture,
        "architecture_hf_id": spec.hf_id,
        "sources": {s.name: s.weight for s in sources},
        "git_rev": _git_rev(),
        "n_train": n_train,
        "n_holdout": len(holdout),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "terminator_id": terminator,
        "lora_targets": lora_targets,
        "projector_modules": projector,
    })

    n_rollbacks = 0
    last_ckpt: Path | None = None
    #: Consecutive soft-regression count per metric (reset by any eval
    #: where the metric is not soft-regressed); at cfg.soft_streak_limit
    #: the streak escalates to a hard regression.
    soft_streaks: dict[str, int] = {}
    #: True while the PREVIOUS eval ended in a rollback. Two rollbacks at
    #: consecutive evals mean the regression is structural (the guard is
    #: guaranteed to re-fire; rollback restores weights but not the data
    #: or LR position), so the run ends early instead of churning --
    #: 2026-08-05: both aug4 epochs burned their second half in exactly
    #: that rollback/re-regress loop and could only ever end at step 0.
    rolled_back_last_eval = False

    def run_hooks_and_guard(step: int, epoch: int) -> None:
        """After each save: run every probe, log one flat eval row, track
        bests, and apply the two-tier regression policy (module docstring,
        ROLLBACK): soft = warn only; hard (multiplier / ceiling / escalated
        soft streak) = act per cfg.on_regression against last_good_ckpt --
        except for warn_only guards, whose hard hits are demoted to loud
        DRIFT WARNINGs. An eval with no hard regression promotes
        last_good_ckpt; a second consecutive rollback raises
        _ConsecutiveRollbackStop (structural, not noise)."""
        nonlocal last_good_ckpt, n_rollbacks, rolled_back_last_eval
        all_metrics: dict[str, float] = {}
        for hook in eval_hooks:
            all_metrics.update(hook(ctx))
        if all_metrics:
            tlog.event("eval", step=step, **all_metrics)
            tlog.eval_row(step, epoch, all_metrics)

        hard_hits: list[str] = []

        def hard_hit(guard, mname: str, value: float, best: float | None,
                     tier: str, detail: str) -> None:
            """Route one would-be hard regression: warn_only guards get a
            loud WARNING and no authority; everything else joins
            hard_hits and acts per cfg.on_regression."""
            if guard.warn_only:
                logger.warning(
                    "DRIFT WARNING on %s: %.5g (%s) -- warn-only guard, "
                    "no rollback (drift meter; MetricGuard docstring)",
                    mname, value, detail,
                )
                tlog.event("drift_warning", metric=mname, value=value,
                           best=best, tier=tier)
                return
            hard_hits.append(mname)
            logger.error("HARD REGRESSION on %s: %.5g (%s)",
                         mname, value, detail)
            tlog.event("REGRESSION", metric=mname, value=value,
                       best=best, tier=tier, action=cfg.on_regression)

        for mname, value in all_metrics.items():
            guard = guards.get(mname)
            if guard is None:
                continue
            best = best_metrics.get(mname)
            # The absolute ceiling outranks best-tracking (MetricGuard.
            # ceiling_breached): it must fire even on an "improving" or
            # first-ever value -- the improvement short-circuit below used
            # to swallow exactly that (a run resumed above the ceiling
            # could decline slowly forever without tripping). A breached
            # value also never becomes best.
            if guard.ceiling_breached(value):
                soft_streaks[mname] = 0
                hard_hit(guard, mname, value, best, tier="ceiling",
                         detail=f"past absolute ceiling {guard.ceiling:g}"
                                + ("" if best is None
                                   else f" (best {best:.5g})"))
                continue
            if guard.is_improvement(value, best):
                best_metrics[mname] = value
                soft_streaks[mname] = 0
                continue
            # best is not None from here (is_improvement is True on None).
            if guard.is_hard_regression(value, best):
                soft_streaks[mname] = 0
                hard_hit(guard, mname, value, best, tier="hard",
                         detail=f"best {best:.5g}, hard bound "
                                f"{guard.hard_multiplier:.1f}x"
                                + ("" if guard.ceiling is None
                                   else f" / ceiling {guard.ceiling:g}"))
            elif guard.is_soft_regression(value, best):
                streak = soft_streaks.get(mname, 0) + 1
                soft_streaks[mname] = streak
                if streak >= cfg.soft_streak_limit:
                    # Persistent drift, not noise: escalate.
                    soft_streaks[mname] = 0
                    hard_hit(guard, mname, value, best,
                             tier=f"soft_streak_{streak}",
                             detail=f"soft-regressed {streak} evals in a "
                                    f"row vs best {best:.5g} -- "
                                    "persistent drift")
                else:
                    # Soft tier: a log line, nothing else -- noise on one
                    # dataset must never trigger weight surgery or freeze
                    # the rollback target.
                    logger.warning(
                        "soft regression on %s: %.5g (best %.5g, tolerance "
                        "%.0f%%, streak %d/%d) -- warn only",
                        mname, value, best, guard.rel_tolerance * 100,
                        streak, cfg.soft_streak_limit,
                    )
                    tlog.event("soft_regression", metric=mname, value=value,
                               best=best, streak=streak)
            else:
                soft_streaks[mname] = 0

        if not hard_hits:
            # Healthy eval (soft wiggles and drift warnings included):
            # this checkpoint becomes the rollback target.
            if last_ckpt is not None:
                last_good_ckpt = last_ckpt
            rolled_back_last_eval = False
            return

        if cfg.on_regression == "abort":
            raise SystemExit(
                f"aborted: hard regression on {hard_hits}; last good "
                f"checkpoint: {last_good_ckpt}"
            )
        if cfg.on_regression == "rollback":
            if last_good_ckpt is None:
                # Unreachable once the step-0 baseline ran, but never
                # crash the guard itself.
                logger.error("rollback requested but no good checkpoint "
                             "exists yet; continuing WITHOUT rollback")
                return
            n_rollbacks += 1
            if rolled_back_last_eval:
                # Two rollbacks at CONSECUTIVE evals: the regression is
                # structural (see the flag's comment above) -- end the
                # run now, loudly, standing behind last_good_ckpt. The
                # caller turns this into a normal early 'done'.
                logger.error(
                    "SECOND CONSECUTIVE ROLLBACK (hard regression on %s "
                    "at the eval right after a rollback): this is "
                    "structural, not noise -- rollback restores weights "
                    "but not the data/LR position, so the guard is "
                    "guaranteed to re-fire and the rest of the run would "
                    "be burned re-training into the same wall. ENDING "
                    "THE RUN EARLY; last good checkpoint: %s",
                    hard_hits, last_good_ckpt,
                )
                tlog.event("consecutive_rollback_stop", metrics=hard_hits,
                           n_rollbacks=n_rollbacks,
                           last_good_checkpoint=str(last_good_ckpt))
                raise _ConsecutiveRollbackStop(hard_hits)
            # Rollback restores the weights but not the data or LR
            # position, so a persistently regressing run oscillates
            # (roll back, re-regress, ...) forever; cap it and hand back
            # the last good checkpoint instead.
            if cfg.max_rollbacks > 0 and n_rollbacks > cfg.max_rollbacks:
                tlog.event("rollback_limit", n_rollbacks=n_rollbacks,
                           last_good_checkpoint=str(last_good_ckpt))
                raise SystemExit(
                    f"aborted: {n_rollbacks} rollbacks exceed "
                    f"max_rollbacks={cfg.max_rollbacks} -- the run is "
                    "oscillating, not converging. Last good checkpoint: "
                    f"{last_good_ckpt}"
                )
            load_adapter_state(model, last_good_ckpt)
            tlog.event("rolled_back", to=str(last_good_ckpt),
                       n_rollbacks=n_rollbacks)
            rolled_back_last_eval = True

    # ------------------------------------------------- baseline (step 0)
    # Save + eval BEFORE the first optimizer step: every guard gets a
    # pre-training baseline (a collapse before the first periodic eval is
    # impossible to miss) and a rollback target always exists. Costs one
    # eval pass.
    last_ckpt = save_checkpoint(
        model, ckpt_root / f"{cfg.label}_step0",
        {"step": 0, "epoch": 0, "git_rev": _git_rev(),
         "sources": {n: len(v) for n, v in by_source.items()},
         "baseline": True},
        tlog,
    )
    run_hooks_and_guard(0, 0)

    # ------------------------------------------------------------- loop
    model.train()
    step = 0
    src_loss_sum: dict[str, float] = {}
    src_loss_n: dict[str, int] = {}
    #: The loss that actually drives the gradient (example_weight applied),
    #: logged as scaled_loss beside the unscaled per-example mean: 'loss'
    #: tracks model quality across epochs, 'scaled_loss' shows how hard the
    #: reward weighting is pushing (weighted_loss, SHAPE VS SCALE).
    scaled_loss_sum = 0.0
    scaled_loss_n = 0
    done = False
    ended_early: str | None = None
    schedule_overrun_logged = False

    try:
        for epoch in range(cfg.epochs):
            if done:
                break
            order = epoch_order(by_source, src_weights, rng)
            batches = epoch_batches(order, cfg.micro_batch, rng)
            from agent.speed_flags import train_prefix_kv_enabled
            if train_prefix_kv_enabled():
                batches = pack_prefix_windows(batches, cfg.grad_accum, rng)
            prefix_state = PrefixKVRuntime()
            optimizer.zero_grad(set_to_none=True)
            for i, exs in enumerate(batches):
                built = collator.build_batch(exs)
                batch_diag = _batch_diag(exs, built)
                tlog.heartbeat({
                    "phase": "pre_forward",
                    "step_completed": step,
                    "epoch": epoch,
                    "microbatch": i,
                    "n_microbatches": len(batches),
                    "batch": batch_diag,
                    "gpu": _gpu_mem_snapshot(),
                })
                # weighted_loss means over the batch's per-example
                # normalized losses scaled by each example's reward
                # (example_weight; SHAPE VS SCALE in its docstring), so
                # each example's gradient contribution is
                # scale/(micro_batch * grad_accum) -- identical to
                # batch-1 training at the same effective batch. The
                # logged per_example stays unscaled (model quality).
                loss, per_example = weighted_loss(
                    model, built["model_inputs"], built["weights"],
                    loss_kind=exs[0].loss, return_per_example=True,
                    example_weight=built["example_weight"],
                    prefix_kv=prefix_state if train_prefix_kv_enabled() else None,
                    prefix_len=exs[0].prefix_n_tokens,
                    prefix_hash=exs[0].prefix_hash,
                    kd_chunk=cfg.kd_lm_head_chunk,
                )
                loss_f = float(loss.detach())
                per_ex = per_example.detach()
                if not math.isfinite(loss_f) or not bool(torch.isfinite(per_ex).all()):
                    tlog.event(
                        "nonfinite_loss", step_completed=step, epoch=epoch,
                        microbatch=i, loss=loss_f,
                        per_example=per_ex.tolist(),
                        batch=batch_diag, gpu=_gpu_mem_snapshot(),
                    )
                    raise RuntimeError(
                        f"non-finite loss {loss_f} at epoch {epoch} "
                        f"microbatch {i} (completed optimizer steps "
                        f"{step}); sources="
                        f"{[ex.source for ex in exs]} "
                        f"n_tokens={[ex.n_tokens for ex in exs]}"
                    )
                (loss / cfg.grad_accum).backward()
                scaled_loss_sum += loss_f
                scaled_loss_n += 1
                for ex, lv in zip(exs, per_ex.tolist()):
                    src_loss_sum[ex.source] = src_loss_sum.get(ex.source, 0.0) + lv
                    src_loss_n[ex.source] = src_loss_n.get(ex.source, 0) + 1

                if (i + 1) % cfg.grad_accum == 0 or i == len(batches) - 1:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        params, cfg.max_grad_norm))
                    if not math.isfinite(grad_norm):
                        tlog.event(
                            "nonfinite_grad", step_completed=step,
                            epoch=epoch, microbatch=i,
                            grad_norm=grad_norm, last_loss=loss_f,
                            batch=batch_diag, gpu=_gpu_mem_snapshot(),
                        )
                        raise RuntimeError(
                            f"non-finite grad_norm {grad_norm} at "
                            f"epoch {epoch} microbatch {i} "
                            f"(completed optimizer steps {step})"
                        )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if step > total_steps and not schedule_overrun_logged:
                        logger.info(
                            "step %d exceeds planned total_steps=%d; "
                            "LR held at floor",
                            step, total_steps,
                        )
                        schedule_overrun_logged = True
                    prefix_state.opt_steps += 1
                    if (cfg.prefix_kv_refresh_steps > 0
                            and prefix_state.opt_steps
                            % cfg.prefix_kv_refresh_steps == 0):
                        prefix_state.cache = None
                        prefix_state.key = None
                    tlog.last_step({
                        "step": step, "epoch": epoch,
                        "last_microbatch_loss": loss_f,
                        "grad_norm": grad_norm,
                        "lr": scheduler.get_last_lr()[0],
                        "batch": batch_diag,
                        "gpu": _gpu_mem_snapshot(),
                    })

                    if step % cfg.log_steps == 0:
                        per_src = {
                            n: round(src_loss_sum[n] / src_loss_n[n], 4)
                            for n in src_loss_sum
                        }
                        tlog.step({
                            "step": step, "epoch": epoch,
                            "loss": sum(src_loss_sum.values())
                                    / max(1, sum(src_loss_n.values())),
                            "scaled_loss": scaled_loss_sum
                                           / max(1, scaled_loss_n),
                            "lr": scheduler.get_last_lr()[0],
                            "grad_norm": grad_norm,
                            "source_loss": per_src,
                        })
                        src_loss_sum.clear()
                        src_loss_n.clear()
                        scaled_loss_sum = 0.0
                        scaled_loss_n = 0

                    if step % cfg.save_steps == 0:
                        last_ckpt = save_checkpoint(
                            model, ckpt_root / f"{cfg.label}_step{step}",
                            {"step": step, "epoch": epoch,
                             "git_rev": _git_rev(),
                             "sources": {n: len(v)
                                         for n, v in by_source.items()},
                             "best_metrics": best_metrics},
                            tlog,
                        )
                        run_hooks_and_guard(step, epoch)

                    if cfg.max_steps and step >= cfg.max_steps:
                        done = True
                        break

        # Final save (skip if the loop saved on the very last step).
        if last_ckpt is None or not str(last_ckpt).endswith(f"step{step}"):
            last_ckpt = save_checkpoint(
                model, ckpt_root / f"{cfg.label}_step{step}",
                {"step": step, "epoch": cfg.epochs, "git_rev": _git_rev(),
                 "sources": {n: len(v) for n, v in by_source.items()},
                 "best_metrics": best_metrics, "final": True},
                tlog,
            )
            run_hooks_and_guard(step, cfg.epochs)
    except _ConsecutiveRollbackStop as exc:
        # Structural regression (guard already logged the full ERROR
        # verdict and the consecutive_rollback_stop event): end the run
        # as a normal, early 'done' standing behind last_good_ckpt, so
        # the orchestrator hands the right weights to the next epoch.
        ended_early = f"consecutive rollbacks (hard regression on {exc.args[0]})"
    except BaseException as exc:
        tlog.record_crash(
            exc, step=step,
            last_good_checkpoint=str(last_good_ckpt),
            last_checkpoint=str(last_ckpt),
            gpu=_gpu_mem_snapshot(),
        )
        raise

    tlog.event("done", steps=step, planned_steps=total_steps,
               final_checkpoint=str(last_ckpt),
               last_good_checkpoint=str(last_good_ckpt),
               best_metrics=best_metrics,
               **({"ended_early": ended_early} if ended_early else {}))
    if ended_early:
        print(f"ENDED EARLY at step {step}: {ended_early}")
    print(f"done. final checkpoint: {last_ckpt}")
    print(f"last good checkpoint (no hard regression at its eval): "
          f"{last_good_ckpt}")
    return 0


# ==================================================================== CLI

def configure_logging() -> None:
    """Console logging for training entry points (CLI and run scripts)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_parser() -> argparse.ArgumentParser:
    """Generic CLI front-end: --data builds JsonlSources, every other flag
    maps 1:1 onto a TrainConfig field (defaults read FROM TrainConfig, so
    the dataclass stays the single source of truth)."""
    d = TrainConfig()
    p = argparse.ArgumentParser(
        prog="python -m training.train",
        description="Source-agnostic QLoRA training "
                    "(see training/TRAINING_OVERVIEW.md)",
    )
    p.add_argument("--data", nargs="+", required=True,
                   help="jsonl file(s), each 'path' or 'path:weight'")
    p.add_argument("--architecture", default=d.architecture,
                   help="MODEL_REGISTRY key (default: MODEL_KEY from .env)")
    p.add_argument("--label", default=d.label,
                   help="run label; names the log dir and checkpoints")
    p.add_argument("--resume-checkpoint", default=d.resume_checkpoint,
                   help="checkpoint name under weights/<architecture>/ to "
                        "resume the adapter from (this CLI only; "
                        "run_weekend / generate_game_traces / agent.runner "
                        "use --checkpoint, and run_weekend rejects this name)")
    p.add_argument("--anchor-checkpoint", default=d.anchor_checkpoint,
                   help="checkpoint whose adapter serves as the frozen "
                        "teacher for kd_anchor examples (the trust region; "
                        "normally = --resume-checkpoint). Default None = "
                        "anchor to the bare base model")
    # recipe knobs (defaults per TRAINING_OVERVIEW.md, via TrainConfig)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--max-steps", type=int, default=d.max_steps)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--scheduler", choices=("cosine", "constant"),
                   default=d.scheduler)
    p.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    p.add_argument("--lr-floor", type=float, default=d.lr_floor,
                   help="cosine decays to this fraction of peak LR")
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--max-grad-norm", type=float, default=d.max_grad_norm,
                   help="gradient-norm clip (RL recipes pair low LR with "
                        "a tight 0.1 clip)")
    p.add_argument("--micro-batch", type=int, default=d.micro_batch,
                   help="examples per forward pass (length-bucketed); "
                        "effective batch = micro_batch * grad_accum")
    p.add_argument("--grad-accum", type=int, default=d.grad_accum)
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--lora-alpha", type=int, default=d.lora_alpha)
    p.add_argument("--lora-dropout", type=float, default=d.lora_dropout)
    p.add_argument("--neftune-alpha", type=float, default=d.neftune_alpha,
                   help="0 disables NEFTune embedding noise")
    p.add_argument("--projector-module", default=d.projector_module,
                   help="module name trained fully via modules_to_save "
                        "(default embed_vision for Gemma 4); "
                        "'none' to train LoRA only")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device)
    # data hygiene (token space -- chars are not a proxy)
    p.add_argument("--max-example-tokens", type=int,
                   default=d.max_example_tokens,
                   help="drop (loudly) examples whose trained sequence "
                        "exceeds this many tokens; 0 disables")
    p.add_argument("--max-example-tokens-analyst", type=int,
                   default=d.max_example_tokens_analyst,
                   help="token cap for analyst_* sources")
    p.add_argument("--prefix-kv-refresh-steps", type=int,
                   default=d.prefix_kv_refresh_steps,
                   help="rebuild train prefix KV every N optimizer steps "
                        "(default 1; try 4 at 3e-6; do not set 200)")
    p.add_argument("--kd-lm-head-chunk", type=int,
                   default=d.kd_lm_head_chunk,
                   help="token positions per lm_head chunk for KD")
    p.add_argument("--max-example-chars", type=int, default=None,
                   help="REMOVED -- use --max-example-tokens")
    # cadence + safety
    p.add_argument("--log-steps", type=int, default=d.log_steps)
    p.add_argument("--save-steps", type=int, default=d.save_steps)
    p.add_argument("--holdout-fraction", type=float,
                   default=d.holdout_fraction)
    p.add_argument("--holdout-cap", type=int, default=d.holdout_cap,
                   help="max held-out examples per source; 0 = uncapped")
    p.add_argument("--on-regression", choices=("warn", "rollback", "abort"),
                   default=d.on_regression)
    p.add_argument("--regression-tolerance", type=float,
                   default=d.regression_tolerance,
                   help="relative tolerance before a guarded metric counts "
                        "as SOFT-regressed (warn only)")
    p.add_argument("--hard-multiplier", type=float, default=d.hard_multiplier,
                   help="a metric this many times worse than its best is a "
                        "HARD regression (rollback/abort)")
    p.add_argument("--soft-streak-limit", type=int, default=d.soft_streak_limit,
                   help="consecutive soft-regressed evals before a metric "
                        "escalates to a hard regression")
    p.add_argument("--max-rollbacks", type=int, default=d.max_rollbacks,
                   help="abort after this many rollbacks in one run")
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.max_example_chars is not None:
        raise SystemExit(
            "--max-example-chars is removed; use --max-example-tokens "
            "(encode-first token count, not characters)"
        )
    sources: list[DataSource] = [parse_data_arg(a) for a in args.data]
    cfg = TrainConfig(**{
        f.name: getattr(args, f.name)
        for f in dataclasses.fields(TrainConfig)
    })
    return run_training(sources, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
