"""Weekend joint S2 run: LoRA and the localizer, S1 frozen.

One example is one image (or one anchor). The loss is reply-token CE
plus the localizer's L2 and cell CE on detached tap-layer states. The
coordinate code stays the frozen code in the start checkpoint.

On a token through the ``]`` that closes ``[REMEMBER ...]``, and on
every token of a sealed reply or ``End the game.``, the injected ``v``
and the localizer's L2 target are ``s``. A ``]`` that only closes
``[MOVE]`` or ``[END_GAME]`` does not start that span. Cell CE for
``v`` is still ignored on midpoint tokens.

The families and their shares are the list in
:mod:`neural_net.s2_families` (``FAMILIES``); ``--mix`` overrides the
shares for one run.

Families marked ``inject="feedback"`` (B, G) do not carry the true point
on their reply tokens. They carry the codes the game would inject: the
localizer's own output, read one token earlier (``_record_feedback``),
so neither the answer line nor the localizer can copy the label. Those
marked ``prompt_readout`` are also supervised at the last prompt token,
where the game's first read happens with no code on it. A turn whose
gaze moves inside the reply (family G's "Look at X. Now, look a little
to the left." answers with two look lines) carries one ``v`` per reply
line; the trainer maps reply tokens to lines by character offset.

Launch (Monday 08:00 America/New_York, cosine from the startup bench):

    cd /workspace/game_saddle && source /venv/main/bin/activate && PYTHONUNBUFFERED=1 python -m neural_net.s2_weekend_train --start localizer_finetuned_v1 --label joint_v1 --monday
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from agent.config import CONFIG
from agent.model import ADAPTERS
from neural_net.coord_embed import CoordEmbedder
from neural_net.localizer import (
    KEPT_LAYER,
    LayerTap,
    Localizer,
    cell_index,
    gather_grid,
    grid_positions,
    v_log_prob,
)
from neural_net.mark_wall import (
    DEFAULT_MARK_BATCH_SIZE,
    DEFAULT_MARK_CLIP_EPS,
    DEFAULT_MARK_EXPLORE_BETA,
    DEFAULT_MARK_K,
    DEFAULT_MARK_KL_STOP,
    DEFAULT_MARK_MAX_NEW_TOKENS,
    DEFAULT_MARK_OOB_WEIGHT,
    DEFAULT_MARK_PPO_EPOCHS,
    DEFAULT_MARK_S_WEIGHT,
    DEFAULT_MARK_SIGMA_EXPLORE,
    DEFAULT_MARK_SIGMA_TIGHT,
    DEFAULT_MARK_TEMPERATURE,
    DEFAULT_MARK_TIGHT_GAMMA,
    DEFAULT_MARK_WINNER_CE_WEIGHT,
    compute_step_mix,
    mark_wall_ppo_step,
    rollout_mark_wall,
    waypoint_reward,
)
from neural_net.paths import full_weights_dir
from neural_net.s2 import (
    _hidden_size,
    assert_readout_blob,
    decode_step,
    load_localizer_state,
    prefill_step,
    write_gemma_meta,
    write_readout,
)
from neural_net.s2_coord_train import (
    Trainer,
    _argv_value,
    _detach_cache,
    _dmesg_oom_lines,
    _factor,
    _holdout_count,
    _hours_until_monday,
    _is_cuda_oom,
    _last_image_index,
    _lcp_len,
    _lm_head_dtype,
    _signal_name,
    _token_aligned,
    _write_json_atomic,
)
from neural_net.s2_pretraining_localizer import (
    MODE_FULL,
    MODE_MID,
    _close_content_index,
)
from neural_net.s2_families import (
    FAMILIES,
    Family,
    build_train_family,
    family,
    family_keys,
    mix_help,
    parse_mix,
    stage_names,
)
from neural_net.s2_weekend_eval import (
    _encode_prompt,
    build_mark_wall_messages,
    messages_for,
    reasoning_items,
    run_eval,
)
from training.external_data import sources_from_manifest
from training.run_weekend import VramMonitor
from training.token_fence import measure_image_soft_tokens
from training.train import (
    ANCHOR_ADAPTER,
    Collator,
    TrainConfig,
    TrainLogger,
    TrainingExample,
    apply_lm_head_chunked,
    build_model,
    configure_logging,
    expand_train_kv,
    materialize,
    resolve_terminator_id,
)

logger = logging.getLogger("s2_weekend")

# Kept for callers that read the old names; the list itself is FAMILIES.
FAMILY_ORDER = family_keys()
STAGE_NAME = stage_names()


def reply_line_targets(
    tokenizer: Any, reply: str, v_lines: list[tuple[float, float]], n_tokens: int,
) -> list[tuple[float, float]]:
    """One ``v`` per supervised reply token (content tokens, then the terminator).

    Token ``k`` belongs to the reply line its first character is on, so a
    newline token stays with the line it closes. The terminator takes the
    last line's ``v``. ``v_lines`` must have one entry per line of ``reply``.
    """
    lines = reply.split("\n")
    if len(lines) != len(v_lines):
        raise RuntimeError(
            f"reply has {len(lines)} lines, v_lines has {len(v_lines)}: {reply!r}"
        )
    enc = tokenizer(reply, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.get("offset_mapping") or []
    ids = enc["input_ids"]
    if len(offsets) != len(ids):
        # No offsets from this tokenizer: rebuild them from the decoded pieces.
        offsets = []
        cursor = 0
        for tid in ids:
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            at = reply.find(piece, cursor) if piece else cursor
            if at < 0:
                raise RuntimeError(f"token {piece!r} not found in {reply!r}")
            offsets.append((at, at + len(piece)))
            cursor = at + len(piece)
    if len(ids) + 1 != n_tokens:
        raise RuntimeError(
            f"reply has {len(ids)} content tokens, supervision span is {n_tokens}"
        )
    out: list[tuple[float, float]] = []
    for span in offsets:
        start = int(span[0])
        line = reply.count("\n", 0, start)
        out.append((float(v_lines[line][0]), float(v_lines[line][1])))
    out.append((float(v_lines[-1][0]), float(v_lines[-1][1])))
    return out


def supervision_span(tokenizer: Any, reply: str, all_mid: bool) -> tuple[int, int]:
    """Weighted reply tokens (content plus the terminator) and how many are mid.

    Mid is the ``[REMEMBER ...]`` span, through the token that contains
    its closing ``]``, and not the terminator. A reply with no
    ``[REMEMBER`` has no mid tokens, so a bare ``[MOVE]`` stays a full
    look at the named place. ``all_mid`` marks the whole reply, including
    the terminator: sealed rooms and ``End the game.``.
    """
    ids = tokenizer(reply, add_special_tokens=False)["input_ids"]
    n_content = len(ids)
    if n_content <= 0:
        raise RuntimeError(f"empty reply: {reply!r}")
    n = n_content + 1
    if all_mid:
        return n, n
    remember_at = reply.find("[REMEMBER")
    if remember_at < 0:
        return n, 0
    bracket_at = reply.find("]", remember_at)
    if bracket_at < 0:
        raise RuntimeError(f"[REMEMBER reply has no closing bracket: {reply!r}")
    earlier = reply.find("]")
    if earlier < remember_at:
        raise RuntimeError(f"a ] appears before [REMEMBER in {reply!r}")
    close = _close_content_index(tokenizer, reply)
    if close < 0 or close >= n_content:
        raise RuntimeError(
            f"closing bracket index {close} outside 0..{n_content - 1} in {reply!r}"
        )
    return n, close + 1


def _tokens_seen(cache: Any) -> int:
    """Tokens the cache has seen. Not the sliding layer's stored key count."""
    if not hasattr(cache, "layers") or not cache.layers:
        raise RuntimeError(f"prefix cache has no layers: {type(cache)!r}")
    layer = cache.layers[0]
    if not hasattr(layer, "get_seq_length"):
        raise RuntimeError(
            f"prefix cache layer 0 ({type(layer).__name__}) has no get_seq_length"
        )
    return int(layer.get_seq_length())


class WeekendTrainer(Trainer):
    def __init__(self, args: argparse.Namespace) -> None:
        args.magnitude = "half"
        args.rl = False
        args.gemma_base = args.start
        super().__init__(args)
        self.mix = parse_mix(args.mix)
        self.freeze_lora = bool(getattr(args, "freeze_lora", False))
        if self.freeze_lora and "F" in self.mix:
            kept = {key: val for key, val in self.mix.items() if key != "F"}
            if not kept:
                raise SystemExit("--freeze-lora cannot run with only family F (anchor)")
            total = sum(kept.values())
            self.mix = {key: val / total for key, val in kept.items()}
            logger.info("--freeze-lora dropped LoRA-only family F; mix=%s", self.mix)
        self.mark_batch_size = int(
            getattr(args, "mark_batch_size", DEFAULT_MARK_BATCH_SIZE)
        )
        self.step_mix = compute_step_mix(self.mix, self.mark_batch_size)
        self.localizer: Localizer | None = None
        self.tap: LayerTap | None = None
        self.holdout: list[TrainingExample] = []
        self.start_dir = full_weights_dir() / args.start
        self.cosine_steps = 0
        self.deadline = 0.0
        self._hours = 0.0
        self._next_eval = 0.0
        self._last_eval_step = -1
        self.opt_lora: Any = None
        self.opt_loc: Any = None
        self.sched_lora: Any = None
        self.sched_loc: Any = None
        self._lora_params: list[Any] = []
        self._loc_params: list[Any] = []
        self._win_sum: dict[str, float] = {}
        self._win_n: dict[str, int] = {}
        self._grid: torch.Tensor | None = None
        self._h_attempts = 0
        self._h_batches = 0
        self._mark_gen: torch.Generator | None = None
        self._mark_log_path: Path | None = None

    def load(self) -> None:
        random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        self.rng = random.Random(self.args.seed)
        self.tlog = TrainLogger(self.label)
        self.vram = VramMonitor(self.label)
        self._require_start()
        # The GSM8K probe has to be on disk before the trunk loads.
        reasoning_items()
        cfg = TrainConfig(
            label=self.label,
            device=self.device,
            neftune_alpha=0.0,
            lr=self.args.lr,
            lr_floor=self.args.lr_floor,
            warmup_ratio=self.args.warmup_ratio,
            max_grad_norm=self.args.max_grad_norm,
        )
        gemma = self.start_dir / "gemma"
        model, processor, _, _ = build_model(
            self.spec,
            cfg,
            CONFIG.hf_token,
            adapter_dir=gemma,
            is_trainable=not self.freeze_lora,
        )
        if not self.freeze_lora:
            model.load_adapter(
                str(gemma), adapter_name=ANCHOR_ADAPTER, is_trainable=False,
            )
        model.set_adapter("default")
        tokenizer = getattr(processor, "tokenizer", processor)
        self.terminator = resolve_terminator_id(model, tokenizer)
        self.collator = Collator(
            processor, ADAPTERS[self.spec.family], self.terminator,
            compute_dtype=torch.bfloat16, device=self.device,
        )
        self.processor = processor
        hidden = _hidden_size(model)
        embedder = CoordEmbedder(hidden).to(device=self.device, dtype=torch.float32)
        embedder.load(self.start_dir / "coord_embed.pt")
        if not embedder.enabled:
            raise RuntimeError(
                f"{self.start_dir / 'coord_embed.pt'} has enabled=False; "
                "this run needs the trained coordinate code"
            )
        embedder.freeze_readout()
        embedder.install(model)
        self.embedder = embedder
        blob = torch.load(
            self.start_dir / "localizer.pt", map_location="cpu", weights_only=True,
        )
        localizer = Localizer(hidden).to(device=self.device, dtype=torch.float32)
        kept = assert_readout_blob(
            blob, localizer, path=str(self.start_dir / "localizer.pt"),
        )
        if kept != KEPT_LAYER:
            raise RuntimeError(f"localizer kept_layer {kept} != {KEPT_LAYER}")
        load_localizer_state(
            localizer, blob["state_dict"], path=str(self.start_dir / "localizer.pt"),
        )
        localizer.to(device=self.device, dtype=torch.float32)
        for param in localizer.parameters():
            param.requires_grad_(True)
        self.localizer = localizer
        self.tap = LayerTap(model, KEPT_LAYER)
        self.model = model
        if self.freeze_lora:
            for param in self.model.parameters():
                param.requires_grad_(False)
        self._load_anchors(cfg)
        self._build_optimizers()
        self.tmp = Path(tempfile.mkdtemp(prefix=f"weekend_{self.label}_"))
        self._mark_gen = torch.Generator(device=self.device).manual_seed(
            int(self.args.seed) + 1337,
        )
        self._mark_log_path = self.tlog.run_dir / "mark_wall.jsonl"
        if self.freeze_lora:
            self.model.eval()
        else:
            self.model.train()
        self.localizer.train()
        logger.info(
            "loaded %s | board_mix %s | step_mix %s | H_batch=%d | freeze_lora=%s "
            "lora lr %.3g localizer lr %.3g v_std lr %.3g | holdout %d anchors %d",
            self.start_dir,
            " ".join(f"{key}={self.mix[key]:.3f}" for key in self.mix),
            " ".join(f"{key}={self.step_mix[key]:.3f}" for key in self.step_mix),
            self.mark_batch_size,
            self.freeze_lora,
            0.0 if self.freeze_lora else self.args.lr,
            self.args.localizer_lr,
            self.args.v_std_lr,
            len(self.holdout),
            len(self.anchors),
        )

    def close(self) -> None:
        if self.tap is not None:
            self.tap.remove()
            self.tap = None
        super().close()

    def place_gaze(self, rng: random.Random, tmp: Path, step: int) -> dict[str, Any]:
        """Coord-tf placement using ``rng`` and ``tmp`` instead of the train stream."""
        old = (self.rng, self.tmp, self.step)
        self.rng, self.tmp, self.step = rng, tmp, step
        try:
            return self._place_image()
        finally:
            self.rng, self.tmp, self.step = old

    def prepare_horizon(self) -> None:
        if self.opt_loc is None or (not self.freeze_lora and self.opt_lora is None):
            raise RuntimeError("prepare_horizon before load")
        rate: float | None
        if int(self.args.cosine_steps) > 0:
            self.cosine_steps = int(self.args.cosine_steps)
            rate = None
        else:
            rate = self._bench_rate()
            remaining = self.deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError("deadline passed during the startup bench")
            self.cosine_steps = max(1, int(round(rate * remaining)))
        self._build_schedulers()
        self._write_start(rate)
        lora_lr = 0.0 if self.sched_lora is None else float(self.sched_lora.get_last_lr()[0])
        loc_lrs = self.sched_loc.get_last_lr()
        logger.info(
            "cosine %d warmup %d | steps/s %s | lr %.3g localizer %.3g v_std %.3g",
            self.cosine_steps,
            int(self.cosine_steps * self.args.warmup_ratio),
            "given" if rate is None else f"{rate:.4f}",
            lora_lr,
            float(loc_lrs[0]),
            float(loc_lrs[1]) if len(loc_lrs) > 1 else float(loc_lrs[0]),
        )

    def train(self) -> None:
        if self.sched_loc is None or (not self.freeze_lora and self.sched_lora is None):
            raise RuntimeError("train before prepare_horizon")
        assert self.model is not None and self.localizer is not None
        assert self.tlog is not None and self.embedder is not None
        if self.freeze_lora:
            self.model.eval()
        else:
            self.model.train()
        self.localizer.train()
        if self.opt_lora is not None:
            self.opt_lora.zero_grad(set_to_none=True)
        self.opt_loc.zero_grad(set_to_none=True)
        self._next_eval = time.monotonic() + float(self.args.eval_hours) * 3600.0
        while time.monotonic() < self.deadline and not self._stop:
            family = self._pick_family()
            if family == "H":
                stepped = self._mark_wall_step()
                if not stepped:
                    continue
            else:
                path: Path | None = None
                assert self.embedder is not None
                try:
                    loss, path, parts = self._example_loss(family)
                    loss_value = float(loss.detach())
                    self._finite(loss_value, "loss")
                    loss.backward()
                finally:
                    self.embedder.clear_pending()
                    if path is not None:
                        path.unlink(missing_ok=True)
                self._optimizer_step(family, loss_value, parts)
            if self.args.save_steps > 0 and self.step % int(self.args.save_steps) == 0:
                self.save("step")
            if time.monotonic() >= self._next_eval:
                self.evaluate()
                self.save("eval")
                self._next_eval = time.monotonic() + float(self.args.eval_hours) * 3600.0
        self._flush_window()
        if self._last_eval_step != self.step:
            self.evaluate()
        if self._signal or self._stop:
            reason = "signal"
        elif self.args.monday:
            reason = "monday"
        else:
            reason = "hours"
        self.save(reason)

    def evaluate(self) -> None:
        assert self.model is not None and self.localizer is not None
        assert self.embedder is not None and self.tlog is not None and self.vram is not None
        self.vram.set_stage("eval")
        self.model.set_adapter("default")
        self.localizer.eval()
        self._use_cache(True)
        try:
            flat = run_eval(self)
        finally:
            self.embedder.clear_pending()
            self._use_cache(False)
            self.localizer.train()
        self.tlog.eval_row(self.step, 0, flat)
        self.tlog.event("eval", step=self.step, **flat)
        self._last_eval_step = self.step

    def save(self, reason: str) -> None:
        if self.model is None or self.localizer is None or self.embedder is None:
            raise RuntimeError("save before the model is loaded")
        if self.tlog is None:
            raise RuntimeError("save before the logger exists")
        root = full_weights_dir()
        step_dir = root / f"{self.label}_step_{self.step:06d}"
        last_dir = root / f"{self.label}_last"
        self._write_save(step_dir, reason)
        self._write_save(last_dir, reason)
        self.tlog.event(
            "save", step=self.step, reason=reason, path=str(step_dir), last=str(last_dir),
        )

    def _require_start(self) -> None:
        if self.args.label == self.args.start:
            raise RuntimeError(
                f"label {self.args.label!r} would overwrite the start checkpoint"
            )
        root = self.start_dir
        required = (
            root / "gemma" / "adapter_model.safetensors",
            root / "localizer.pt",
            root / "coord_embed.pt",
            root / "s1.pt",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "start checkpoint is missing " + ", ".join(missing)
            )

    def _load_anchors(self, cfg: TrainConfig) -> None:
        assert self.processor is not None
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="weekend_fence_") as tmp:
            image = Path(tmp) / "measure.png"
            Image.new("RGB", (32, 32), (18, 18, 18)).save(image)
            soft = measure_image_soft_tokens(self.processor, str(image))
        by_source = materialize(
            sources_from_manifest(), cfg,
            processor=self.processor, image_soft_tokens=soft,
        )
        kept: list[TrainingExample] = []
        holdout: list[TrainingExample] = []
        for exs in by_source.values():
            self.rng.shuffle(exs)
            n_hold = _holdout_count(len(exs))
            if n_hold >= len(exs):
                raise RuntimeError(
                    f"holdout consumed every example of a source ({len(exs)})"
                )
            holdout.extend(exs[:n_hold])
            kept.extend(exs[n_hold:])
        if not kept:
            raise RuntimeError("anchor sources produced no training examples")
        if not holdout:
            raise RuntimeError("anchor sources produced no holdout examples")
        self.anchors = kept
        self.holdout = holdout

    def _build_optimizers(self) -> None:
        import bitsandbytes as bnb

        assert self.model is not None and self.localizer is not None and self.embedder is not None
        lora = [param for param in self.model.parameters() if param.requires_grad]
        loc_body: list[Any] = []
        loc_std: list[Any] = []
        for name, param in self.localizer.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("v_std_head."):
                loc_std.append(param)
            else:
                loc_body.append(param)
        loc = loc_body + loc_std
        if not self.freeze_lora and not lora:
            raise RuntimeError("no trainable LoRA parameters")
        if self.freeze_lora and lora:
            raise RuntimeError("--freeze-lora left trainable LoRA parameters")
        if not loc_body or not loc_std:
            raise RuntimeError("missing trainable localizer body or v_std_head parameters")
        lora_ids = {id(param) for param in lora}
        if any(id(param) in lora_ids for param in loc):
            raise RuntimeError("localizer parameters are inside the LoRA optimizer")
        if {id(param) for param in self.embedder.parameters()} & lora_ids:
            raise RuntimeError("coord embedder is trainable")
        self.opt_loc = torch.optim.AdamW(
            [
                {
                    "params": loc_body,
                    "lr": float(self.args.localizer_lr),
                    "weight_decay": 0.01,
                },
                {
                    "params": loc_std,
                    "lr": float(self.args.v_std_lr),
                    "weight_decay": 0.0,
                },
            ],
        )
        if self.freeze_lora:
            self.opt_lora = None
            self.optimizer = self.opt_loc
        else:
            self.opt_lora = bnb.optim.PagedAdamW8bit(
                lora, lr=self.args.lr, weight_decay=0.0,
            )
            self.optimizer = self.opt_lora
        self._lora_params = lora
        self._loc_params = loc

    def _build_schedulers(self) -> None:
        warmup = int(self.cosine_steps * float(self.args.warmup_ratio))
        total = int(self.cosine_steps)
        floor = float(self.args.lr_floor)

        def factor(
            step: int, _warmup: int = warmup, _total: int = total, _floor: float = floor,
        ) -> float:
            return _factor(step, _warmup, _total, _floor)

        self.sched_loc = torch.optim.lr_scheduler.LambdaLR(self.opt_loc, factor)
        if self.opt_lora is not None:
            self.sched_lora = torch.optim.lr_scheduler.LambdaLR(self.opt_lora, factor)
            self.scheduler = self.sched_lora
        else:
            self.sched_lora = None
            self.scheduler = self.sched_loc

    def _pick_family(self) -> str:
        roll = self.rng.random()
        acc = 0.0
        chosen: str | None = None
        for key, weight in self.step_mix.items():
            chosen = key
            acc += weight
            if roll < acc:
                return key
        if chosen is None:
            raise RuntimeError("mixture is empty")
        return chosen

    def _example_loss(
        self, key: str,
    ) -> tuple[torch.Tensor, Path | None, dict[str, tuple[float, int]]]:
        assert self.embedder is not None and self.vram is not None and self.tmp is not None
        self.embedder.clear_pending()
        spec = family(key)
        if spec.build is None:
            loss, parts = self._anchor_loss()
            self._discard_tap()
            value = float(loss.detach())
            merged = dict(parts)
            merged[spec.key] = (value, 1)
            merged["lm"] = (value, 1)
            return loss, None, merged
        batch = build_train_family(
            spec.key, self.rng, self.tmp, self.step, self._place_image,
        )
        self.vram.set_stage(spec.stage)
        try:
            self._use_cache(True)
            try:
                loss, parts = self._joint(batch, spec)
            finally:
                self._use_cache(False)
        except Exception:
            batch.path.unlink(missing_ok=True)
            raise
        return loss, batch.path, parts

    def _joint(
        self, batch: Any, spec: Family,
    ) -> tuple[torch.Tensor, dict[str, tuple[float, int]]]:
        family = spec.key
        assert (
            self.model is not None and self.embedder is not None
            and self.localizer is not None and self.tap is not None
            and self.collator is not None and self.vram is not None
        )
        self._discard_tap()
        builds, metas = self._collate(batch)
        ids_rows = [build["model_inputs"]["input_ids"][0] for build in builds]
        lcp = _lcp_len(ids_rows)
        # Identical prompts (one user line, several replies) share every
        # token through the reply. The token that predicts the first reply
        # token has to sit in the suffix, so the cache stops one before it.
        earliest = min(self._first_reply(build) for build in builds)
        if earliest < 1:
            raise RuntimeError("a reply starts at the first token")
        lcp = min(lcp, earliest - 1)
        if lcp <= 0:
            raise RuntimeError("common prefix is empty after leaving room for the reply")
        for row in ids_rows:
            if int(row.numel()) <= lcp:
                raise RuntimeError(
                    f"common prefix {lcp} consumed a row of length {int(row.numel())}"
                )
        image_at = max(_last_image_index(build["model_inputs"]) for build in builds)
        if image_at >= lcp:
            raise RuntimeError(
                f"common prefix of {lcp} tokens does not cover the image "
                f"(last image token at {image_at})"
            )
        for build, meta in zip(builds, metas):
            n_weight = int((build["weights"][0] != 0).sum())
            if n_weight != int(meta["n_tokens"]):
                raise RuntimeError(
                    f"reply tokens {n_weight} != supervision span {meta['n_tokens']}"
                )
            if int(meta["n_mid"]) > n_weight:
                raise RuntimeError(
                    f"mid span {meta['n_mid']} longer than the reply ({n_weight})"
                )
        pref = self._prefix_batch(builds[0]["model_inputs"], lcp)
        positions = grid_positions(pref)
        self._heartbeat(spec.stage, "prefill", 1, lcp)
        with torch.no_grad():
            out = self.model(**pref, use_cache=True, logits_to_keep=1)
        if out.past_key_values is None:
            raise RuntimeError("prefix forward returned no past_key_values")
        cache = out.past_key_values
        hidden = self.tap.take()
        if int(hidden.shape[1]) != lcp:
            raise RuntimeError(
                f"prefill tap length {int(hidden.shape[1])} != prefix {lcp}"
            )
        self._grid = gather_grid(hidden, positions).detach()
        _detach_cache(cache)
        seen = _tokens_seen(cache)
        if seen != lcp:
            raise RuntimeError(f"prefix cache saw {seen} tokens, common prefix is {lcp}")
        # Feedback families (B, G) are scored from the picture. The true
        # point on their reply would let the answer line and the localizer
        # copy it, so they carry the codes the game would inject: the
        # localizer's own reads, one token behind. Recorded in eval, as
        # the game runs.
        recorded = None
        if spec.inject == "feedback":
            recorded = self._record_feedback(builds, metas, spec.stage)
        elif spec.inject != "oracle":
            raise RuntimeError(f"family {family!r} has inject {spec.inject!r}")
        if self.freeze_lora:
            self.model.eval()
        else:
            self.model.train()
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        packed, positions, coords, predictors, labels = self._suffix_pack(builds, metas, lcp)
        for index, meta in enumerate(metas):
            n_mid = int(meta["n_mid"])
            if n_mid:
                coords[index, :n_mid, 2:4] = coords[index, :n_mid, 0:2]
            # Oracle codes on a reply whose gaze moves between lines: each
            # token gets its own line's v (jittered like the rest).
            if recorded is None and meta.get("v_tokens") is not None:
                sx, sy = meta["points"][0]
                for token, (vx, vy) in enumerate(meta["v_tokens"]):
                    row = self._jitter(((sx, sy), (vx, vy)), meta["agent"])
                    coords[index, token, 2:4] = torch.tensor(row[2:4], device=coords.device)
        if recorded is not None:
            for index, codes in enumerate(recorded):
                n = int(codes.shape[0])
                if n != int(metas[index]["n_tokens"]):
                    raise RuntimeError(
                        f"recorded {n} codes for a reply of {metas[index]['n_tokens']} tokens"
                    )
                coords[index, :n] = codes
        packed["past_key_values"] = expand_train_kv(cache, len(builds))
        width = int(packed["input_ids"].shape[1])
        self._heartbeat(spec.stage, "suffix", len(builds), lcp + width)
        self.embedder.set_pending(coords, positions)
        if self.freeze_lora:
            with torch.no_grad():
                out = self.model(
                    **packed, use_cache=True, output_hidden_states=False, logits_to_keep=1,
                )
            if out.past_key_values is None:
                raise RuntimeError(
                    "suffix forward returned no past_key_values; the prefix cache was dropped"
                )
            lm = None
        else:
            out = self.model(
                **packed, use_cache=True, output_hidden_states=True, logits_to_keep=1,
            )
            if out.past_key_values is None:
                raise RuntimeError(
                    "suffix forward returned no past_key_values; the prefix cache was dropped"
                )
            hidden_states = getattr(out, "hidden_states", None)
            if not hidden_states:
                raise RuntimeError("suffix forward returned no hidden states")
            lm_hidden = hidden_states[-1]
            if int(lm_hidden.shape[1]) != width:
                raise RuntimeError(
                    f"suffix hidden length {int(lm_hidden.shape[1])} != {width}"
                )
            if not predictors:
                raise RuntimeError("image batch has no reply tokens")
            gathered = torch.stack(
                [lm_hidden[row, index] for row, index in predictors], dim=0,
            )
            gathered = gathered.to(dtype=_lm_head_dtype(self.model))
            logits = apply_lm_head_chunked(self.model, gathered, 1024)
            target = torch.tensor(labels, dtype=torch.long, device=gathered.device)
            token_loss = torch.nn.functional.cross_entropy(
                logits.float(), target, reduction="none",
            )
            lm = token_loss.mean()
        tapped = self.tap.take()
        queries = self._reply_queries(tapped, positions, metas)
        label_rows, mode_rows = self._label_rows(metas)
        if spec.prompt_readout:
            # The game's first read is at the last prompt token, with no
            # code on it. Supervise the localizer at that position too,
            # with the first reply token's gaze.
            queries = torch.cat(
                [queries, self._prompt_queries(tapped, positions)], dim=0,
            )
            for meta in metas:
                sx, sy = meta["points"][0]
                v_tokens = meta.get("v_tokens")
                vx, vy = v_tokens[0] if v_tokens is not None else meta["points"][1]
                label_rows.append([float(sx), float(sy), float(vx), float(vy)])
                mode_rows.append(MODE_FULL)
        if int(queries.shape[0]) != len(label_rows):
            raise RuntimeError(
                f"localizer queries {int(queries.shape[0])} != labels {len(label_rows)}"
            )
        loc, v_rms = self._readout_loss(
            queries,
            torch.tensor(label_rows, dtype=torch.float32, device=self.device),
            torch.tensor(mode_rows, dtype=torch.long, device=self.device),
        )
        self._finite(float(loc.detach()), "localizer_loss")
        if v_rms is not None:
            self._finite(v_rms, "v_rms")
        weight = float(self.args.localizer_weight)
        if self.freeze_lora:
            if weight == 0.0:
                raise RuntimeError("--freeze-lora requires --localizer-weight != 0")
            total = weight * loc
            parts: dict[str, tuple[float, int]] = {
                family: (float(total.detach()), 1),
                "localizer": (float(loc.detach()), 1),
            }
        else:
            assert lm is not None
            total = lm + weight * loc if weight != 0.0 else lm
            parts = {
                family: (float(total.detach()), 1),
                "lm": (float(lm.detach()), 1),
                "localizer": (float(loc.detach()), 1),
            }
        if v_rms is not None:
            parts["v_rms"] = (v_rms, 1)
        return total, parts

    def _collate(self, batch: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert self.collator is not None
        tokenizer = self.collator.tokenizer
        builds = []
        metas = []
        if not batch.turns:
            raise RuntimeError(f"family {batch.family} produced no replies")
        for turn in batch.turns:
            example = TrainingExample(
                messages=messages_for(batch, turn),
                target_text=turn.reply,
                loss="ce",
                source="s2_weekend",
            )
            n_tokens, n_mid = supervision_span(tokenizer, turn.reply, turn.all_mid)
            builds.append(self.collator.build(example))
            v_tokens = None
            if turn.v_lines is not None:
                if n_mid:
                    raise RuntimeError("per-line gaze targets on a reply with a mid span")
                v_tokens = reply_line_targets(tokenizer, turn.reply, turn.v_lines, n_tokens)
                last = v_tokens[-1]
                if abs(last[0] - turn.v[0]) > 1e-9 or abs(last[1] - turn.v[1]) > 1e-9:
                    raise RuntimeError("turn.v is not the last entry of v_lines")
            metas.append({
                "points": (turn.s, turn.v),
                "agent": turn.agent,
                "n_tokens": n_tokens,
                "n_mid": n_mid,
                "v_tokens": v_tokens,
            })
        return builds, metas

    def _first_reply(self, build: dict[str, Any]) -> int:
        index = (build["weights"][0] != 0).nonzero(as_tuple=False).flatten()
        if int(index.numel()) == 0:
            raise RuntimeError("a reply has no weighted tokens")
        return int(index[0].item())

    def _prefix_batch(self, model_inputs: dict[str, Any], lcp: int) -> dict[str, Any]:
        seq = int(model_inputs["input_ids"].shape[1])
        pref: dict[str, Any] = {
            "input_ids": model_inputs["input_ids"][:, :lcp],
            "attention_mask": torch.ones(1, lcp, dtype=torch.long, device=self.device),
            "position_ids": torch.arange(lcp, device=self.device).unsqueeze(0),
        }
        for key, val in model_inputs.items():
            if key in ("input_ids", "attention_mask") or not torch.is_tensor(val):
                continue
            if _token_aligned(key, val, seq):
                pref[key] = val[:, :lcp]
            else:
                pref[key] = val
        return pref

    def _record_feedback(
        self, builds: list[dict[str, Any]], metas: list[dict[str, Any]], stage: str,
    ) -> list[torch.Tensor]:
        """The codes the game would inject on each reply token.

        ``S1S2.generate`` injects, on reply token ``k``, the localizer
        output read at token ``k - 1``; token 0 gets the prefill read at
        the last prompt token. This runs that loop with the gold reply
        tokens through :func:`prefill_step` and :func:`decode_step`, and
        returns one ``[n_tokens, 4]`` tensor per reply. The model must
        be in eval, as it is in the game.
        """
        assert self.model is not None and self.tap is not None
        assert self.localizer is not None and self.embedder is not None
        if self.model.training:
            raise RuntimeError("feedback recording needs model.eval()")
        recorded: list[torch.Tensor] = []
        for build, meta in zip(builds, metas):
            full = build["model_inputs"]
            ids = full["input_ids"][0]
            index = (build["weights"][0] != 0).nonzero(as_tuple=False).flatten()
            n_tokens = int(meta["n_tokens"])
            if int(index.numel()) != n_tokens:
                raise RuntimeError(
                    f"reply tokens {int(index.numel())} != supervision span {n_tokens}"
                )
            first = int(index[0])
            if int(index[-1]) - first + 1 != n_tokens:
                raise RuntimeError("reply tokens are not one contiguous span")
            self._heartbeat(stage, "feedback", 1, first + n_tokens)
            self._discard_tap()
            _logits, coords, past, grid = prefill_step(
                self.model, self.tap, self.localizer, self.embedder,
                self._prefix_batch(full, first),
                sample_v=False,
            )
            if grid is None:
                raise RuntimeError("feedback recording found no image tokens")
            codes = [coords]
            seq_len = first
            # The terminator is never fed in the game. Its position gets
            # the read at the last content token, so one fewer step.
            for k in range(n_tokens - 1):
                _logits, coords, past = decode_step(
                    self.model, self.tap, self.localizer, self.embedder,
                    grid, ids[first + k].view(1), past, seq_len,
                    prev_coords=coords,
                    sample_v=False,
                )
                seq_len += 1
                codes.append(coords)
            # These were made under inference_mode. A clone outside it
            # is an ordinary tensor the suffix forward can read.
            recorded.append(torch.cat(codes, dim=0).clone())
        return recorded

    def _prompt_queries(
        self, hidden: torch.Tensor, positions: torch.Tensor,
    ) -> torch.Tensor:
        """Tap hidden at each row's last prompt token.

        That is the position before the first reply token. It carries no
        code, and it is where the game reads its first ``(s, v)``.
        """
        rows = []
        for index in range(int(positions.shape[0])):
            at = int(positions[index, 0]) - 1
            if at < 0:
                raise RuntimeError("the last prompt token is inside the cached prefix")
            rows.append(hidden[index, at])
        return torch.stack(rows, dim=0).detach()

    def _reply_queries(
        self, hidden: torch.Tensor, positions: torch.Tensor, metas: list[dict[str, Any]],
    ) -> torch.Tensor:
        if hidden.dim() != 3:
            raise RuntimeError(
                f"tap hidden rank {hidden.dim()} shape {tuple(hidden.shape)}"
            )
        if int(hidden.shape[0]) != len(metas):
            raise RuntimeError(
                f"tap batch {int(hidden.shape[0])} != replies {len(metas)}"
            )
        chunks = []
        for index, meta in enumerate(metas):
            n = int(meta["n_tokens"])
            chunks.append(hidden[index].index_select(0, positions[index, :n]))
        return torch.cat(chunks, dim=0).detach()

    def _label_rows(
        self, metas: list[dict[str, Any]],
    ) -> tuple[list[list[float]], list[int]]:
        """Clean ``(s, v)``. Mid tokens use ``v = s`` for the L2 target; a
        reply with per-line targets uses its own token's ``v``."""
        rows: list[list[float]] = []
        modes: list[int] = []
        for meta in metas:
            sx, sy = meta["points"][0]
            vx, vy = meta["points"][1]
            n_mid = int(meta["n_mid"])
            v_tokens = meta.get("v_tokens")
            for token in range(int(meta["n_tokens"])):
                if token < n_mid:
                    rows.append([float(sx), float(sy), float(sx), float(sy)])
                    modes.append(MODE_MID)
                else:
                    tx, ty = v_tokens[token] if v_tokens is not None else (vx, vy)
                    rows.append([float(sx), float(sy), float(tx), float(ty)])
                    modes.append(MODE_FULL)
        if not rows:
            raise RuntimeError("localizer labels are empty")
        return rows, modes

    def _readout_loss(
        self, queries: torch.Tensor, labels: torch.Tensor, modes: torch.Tensor,
    ) -> tuple[torch.Tensor, float | None]:
        assert self.localizer is not None
        grid = self._grid
        if grid is None or grid.dim() != 3 or int(grid.shape[0]) != 1:
            raise RuntimeError("joint step has no single-image grid")
        n = int(queries.shape[0])
        if n != int(labels.shape[0]) or n != int(modes.shape[0]):
            raise RuntimeError("localizer rows do not line up")
        pred, cell_logits = self.localizer(
            grid.detach().expand(n, -1, -1), queries.unsqueeze(1),
        )
        pred = pred[:, 0, :]
        logits = cell_logits[:, 0]
        err = (pred - labels).pow(2)
        full = modes == MODE_FULL
        mid = modes == MODE_MID
        if int((full | mid).sum()) != n:
            raise RuntimeError("a reply token is neither full nor mid")
        terms: list[torch.Tensor] = []
        weights: list[int] = []
        if bool(full.any()):
            terms.append(err[full].mean())
            weights.append(int(full.sum()))
        if bool(mid.any()):
            # v's label is s on these tokens, so both heads are supervised.
            terms.append(err[mid].mean())
            weights.append(int(mid.sum()))
        if not terms:
            raise RuntimeError("localizer loss has no tokens")
        coord = terms[0] * float(weights[0])
        for term, count in zip(terms[1:], weights[1:]):
            coord = coord + term * float(count)
        coord = coord / float(sum(weights))
        ces: list[torch.Tensor] = []
        for head, sl in enumerate((slice(0, 2), slice(2, 4))):
            target = cell_index(labels[:, sl]).clone()
            if head > 0:
                target[mid] = -1
            if bool((target != -1).any()):
                ces.append(torch.nn.functional.cross_entropy(
                    logits[:, head, :], target, ignore_index=-1,
                ))
            else:
                ces.append(logits.new_zeros(()))
        cell = torch.stack(ces).mean()
        loss = coord + float(self.args.cell_ce_weight) * cell
        v_rms = None
        if bool(full.any()):
            dist2 = err.detach()[full][:, 2:4].sum(dim=-1)
            v_rms = float(dist2.mean().sqrt())
        return loss, v_rms

    def _append_mark_wall_log(self, row: dict[str, Any]) -> None:
        if self._mark_log_path is None:
            return
        self._mark_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._mark_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _mark_wall_step(self) -> bool:
        """One on-policy Family H minibatch step: collect ``mark_batch_size``
        sealed 1-gold blocked boards (each with 1 text rollout and ``K`` draws),
        then run one batched Localizer-only PPO/GRPO update at the closing ``]``
        of ``[MARK]``. Returns False only if zero boards emitted ``[MARK]``."""
        assert (
            self.model is not None and self.localizer is not None
            and self.tap is not None and self.embedder is not None
            and self.collator is not None and self.vram is not None
            and self.tmp is not None and self.opt_loc is not None
            and self.sched_loc is not None and self._mark_gen is not None
        )
        target_m = max(1, int(self.mark_batch_size))
        max_attempts = max(target_m, 2 * target_m)
        k = int(self.args.mark_k)
        self.vram.set_stage("mark_wall")

        collected: list[dict[str, Any]] = []
        last_prompt_len = 0
        try:
            self.model.eval()
            self.localizer.eval()
            self._use_cache(True)
            for _attempt in range(max_attempts):
                if len(collected) >= target_m:
                    break
                if self._stop:
                    return False
                self._h_attempts += 1
                h_step = self._h_attempts
                path, settings, messages = build_mark_wall_messages(
                    self.rng, self.tmp, self.step, tag=f"train_mw_{h_step}",
                )
                try:
                    self._discard_tap()
                    inputs = _encode_prompt(self, messages)
                    last_prompt_len = int(inputs["input_ids"].shape[1])
                    self._heartbeat(
                        "mark_wall",
                        f"rollout_{len(collected) + 1}/{target_m}",
                        1,
                        last_prompt_len,
                    )
                    roll = rollout_mark_wall(
                        self.model,
                        self.tap,
                        self.localizer,
                        self.embedder,
                        inputs,
                        tokenizer=self.collator.tokenizer,
                        terminator=int(self.terminator),
                        temperature=float(self.args.mark_temperature),
                        max_new_tokens=int(self.args.mark_max_new_tokens),
                        generator=self._mark_gen,
                    )
                finally:
                    self.embedder.clear_pending()
                    path.unlink(missing_ok=True)

                if not roll["emitted_mark"] or roll["mark_query"] is None:
                    self._win_sum["H_mark_rate"] = self._win_sum.get("H_mark_rate", 0.0)
                    self._win_n["H_mark_rate"] = self._win_n.get("H_mark_rate", 0) + 1
                    self._append_mark_wall_log({
                        "step": self.step,
                        "h_step": h_step,
                        "t": round(time.time(), 3),
                        "emitted_mark": False,
                        "n_reply_tokens": int(roll["n_tokens"]),
                        "reply": roll["text"],
                    })
                    continue

                agent = (float(settings["agent_x"]), float(settings["agent_y"]))
                gold = (float(settings["gold"][0][0]), float(settings["gold"][0][1]))
                walls = settings["walls"]
                interior_wall = [float(x) for x in walls[-1]]
                grid = roll["grid"]
                mark_query = roll["mark_query"]

                with torch.no_grad():
                    coords_old, _logits_old, v_std_old = self.localizer.forward_dist(
                        grid, mark_query,
                    )
                    mu_old = coords_old[0, 0, 2:4].detach()
                    sigma_old = v_std_old[0, 0].detach()
                    noise = torch.randn(
                        (k, 2),
                        device=mu_old.device, dtype=torch.float32,
                        generator=self._mark_gen,
                    )
                    v_raw = mu_old.unsqueeze(0) + sigma_old.unsqueeze(0) * noise
                    old_log_prob = v_log_prob(
                        v_raw, mu_old.expand(k, 2), sigma_old.expand(k, 1),
                    )

                v_pts_cpu = v_raw.detach().cpu().tolist()
                rew_list = [waypoint_reward(pt, agent, gold, walls) for pt in v_pts_cpu]
                rewards = torch.tensor(
                    rew_list, dtype=torch.float32, device=mu_old.device,
                )
                n_wins = int(sum(1 for r in rew_list if r > 0.5))
                win_rate = float(n_wins) / float(k)
                mu_before = [round(float(v), 6) for v in mu_old.cpu().tolist()]
                sigma_before = round(float(sigma_old.cpu().item()), 6)
                mu_win = waypoint_reward(mu_before, agent, gold, walls) > 0.5

                collected.append({
                    "h_step": h_step,
                    "n_tokens": int(roll["n_tokens"]),
                    "reply": roll["text"],
                    "agent": agent,
                    "gold": gold,
                    "walls": walls,
                    "interior_wall": interior_wall,
                    "grid": grid,
                    "mark_query": mark_query,
                    "mu_old": mu_old,
                    "sigma_old": sigma_old,
                    "v_raw": v_raw,
                    "old_log_prob": old_log_prob,
                    "rewards": rewards,
                    "n_wins": n_wins,
                    "win_rate": win_rate,
                    "mu_before": mu_before,
                    "sigma_before": sigma_before,
                    "mu_win": mu_win,
                })

            if not collected:
                return False

            m_got = len(collected)
            grids = torch.cat([c["grid"] for c in collected], dim=0)
            queries = torch.cat([c["mark_query"] for c in collected], dim=0)
            s_trues = torch.tensor(
                [c["agent"] for c in collected],
                dtype=torch.float32, device=self.device,
            )
            rewards_t = torch.stack([c["rewards"] for c in collected], dim=0)
            v_raw_t = torch.stack([c["v_raw"] for c in collected], dim=0)
            mu_old_t = torch.stack([c["mu_old"] for c in collected], dim=0)
            sigma_old_t = torch.stack([c["sigma_old"] for c in collected], dim=0)
            old_lp_t = torch.stack([c["old_log_prob"] for c in collected], dim=0)

            self._heartbeat("mark_wall", "ppo", m_got * k, last_prompt_len)
            metrics = mark_wall_ppo_step(
                self.localizer,
                self.opt_loc,
                self._loc_params,
                grid=grids,
                mark_query=queries,
                s_true=s_trues,
                rewards=rewards_t,
                v_raw=v_raw_t,
                mu_old=mu_old_t,
                sigma_old=sigma_old_t,
                old_log_prob=old_lp_t,
                ppo_epochs=int(self.args.mark_ppo_epochs),
                clip_eps=float(self.args.mark_clip_eps),
                kl_stop=float(self.args.mark_kl_stop),
                explore_beta=float(self.args.mark_explore_beta),
                sigma_explore=float(self.args.mark_sigma_explore),
                tight_gamma=float(self.args.mark_tight_gamma),
                sigma_tight=float(self.args.mark_sigma_tight),
                s_weight=float(self.args.mark_s_weight),
                oob_weight=float(self.args.mark_oob_weight),
                winner_ce_weight=float(self.args.mark_winner_ce_weight),
                cell_ce_weight=float(self.args.cell_ce_weight),
                clip_norm=float(self.args.localizer_clip),
                frozen_params=self._lora_params,
            )
            self.sched_loc.step()
            self.step += 1
            self._h_batches += 1

            loc_lrs = self.sched_loc.get_last_lr()
            loc_lr = float(loc_lrs[0])
            v_std_lr = float(loc_lrs[1]) if len(loc_lrs) > 1 else loc_lr
            now = round(time.time(), 3)
            for idx, item in enumerate(collected):
                mu_after_i = metrics["mu_after_list"][idx]
                mu_after_win = waypoint_reward(
                    mu_after_i, item["agent"], item["gold"], item["walls"],
                ) > 0.5
                self._append_mark_wall_log({
                    "step": self.step,
                    "batch_id": self._h_batches,
                    "batch_size": m_got,
                    "h_step": item["h_step"],
                    "t": now,
                    "emitted_mark": True,
                    "n_reply_tokens": item["n_tokens"],
                    "reply": item["reply"],
                    "sigma_before": item["sigma_before"],
                    "sigma_after": metrics["sigma_after_list"][idx],
                    "mu_before": item["mu_before"],
                    "mu_after": mu_after_i,
                    "mu_win": item["mu_win"],
                    "mu_after_win": mu_after_win,
                    "win_rate": round(item["win_rate"], 6),
                    "n_wins": item["n_wins"],
                    "k": k,
                    "s_pred": metrics["s_pred_list"][idx],
                    "s_true": [round(item["agent"][0], 6), round(item["agent"][1], 6)],
                    "s_err": metrics["s_err_list"][idx],
                    "pg_loss": round(metrics["pg_loss"], 6),
                    "winner_ce_loss": round(metrics["winner_ce_loss"], 6),
                    "explore_loss": round(metrics["explore_loss"], 6),
                    "tight_loss": round(metrics["tight_loss"], 6),
                    "oob_loss": round(metrics["oob_loss"], 6),
                    "s_loss": round(metrics["s_loss"], 6),
                    "total_loss": round(metrics["total_loss"], 6),
                    "kl": round(metrics["kl"], 6),
                    "ppo_epochs_run": int(metrics["ppo_epochs_run"]),
                    "grad_norm_localizer": round(metrics["grad_norm_localizer"], 6),
                    "localizer_lr": loc_lr,
                    "v_std_lr": v_std_lr,
                    "agent_xy": [round(item["agent"][0], 6), round(item["agent"][1], 6)],
                    "gold_xy": [round(item["gold"][0], 6), round(item["gold"][1], 6)],
                    "interior_wall": [round(v, 6) for v in item["interior_wall"]],
                })

            mean_wr = sum(c["win_rate"] for c in collected) / float(m_got)
            mean_mu_win = sum(1.0 for c in collected if c["mu_win"]) / float(m_got)
            mean_sig = sum(c["sigma_before"] for c in collected) / float(m_got)
            parts: dict[str, tuple[float, int]] = {
                "H": (metrics["total_loss"], 1),
                "localizer": (metrics["total_loss"], 1),
                "H_win_rate": (mean_wr, m_got),
                "H_mu_win": (mean_mu_win, m_got),
                "H_sigma": (mean_sig, m_got),
                "H_mark_rate": (1.0, m_got),
                "H_s_err": (metrics["s_err"], m_got),
                "H_oob": (metrics["oob_loss"], 1),
                "H_wce": (metrics["winner_ce_loss"], 1),
            }
            self._log_step(
                "H", metrics["total_loss"], 0.0, metrics["grad_norm_localizer"], parts,
            )
            return True
        finally:
            self.embedder.clear_pending()
            self._use_cache(False)
            if not self.freeze_lora:
                self.model.train()
            self.localizer.train()

    def _bench_mark_wall(self) -> None:
        """One untimed/timed Family H forward+backward without stepping optimizers."""
        assert (
            self.model is not None and self.localizer is not None
            and self.tap is not None and self.embedder is not None
            and self.collator is not None and self.tmp is not None
            and self.opt_loc is not None and self._mark_gen is not None
        )
        path, _settings, messages = build_mark_wall_messages(
            self.rng, self.tmp, self.step, tag="bench_mw",
        )
        try:
            self.model.eval()
            self.localizer.eval()
            self._use_cache(True)
            self._discard_tap()
            inputs = _encode_prompt(self, messages)
            roll = rollout_mark_wall(
                self.model,
                self.tap,
                self.localizer,
                self.embedder,
                inputs,
                tokenizer=self.collator.tokenizer,
                terminator=int(self.terminator),
                temperature=float(self.args.mark_temperature),
                max_new_tokens=int(self.args.mark_max_new_tokens),
                generator=self._mark_gen,
            )
            if roll["emitted_mark"] and roll["mark_query"] is not None:
                self.localizer.train()
                coords, _logits, v_std = self.localizer.forward_dist(
                    roll["grid"], roll["mark_query"],
                )
                dummy = coords.pow(2).mean() + v_std.pow(2).mean()
                dummy.backward()
        finally:
            self.embedder.clear_pending()
            self._use_cache(False)
            path.unlink(missing_ok=True)
            self.opt_loc.zero_grad(set_to_none=True)
            if self.opt_lora is not None:
                self.opt_lora.zero_grad(set_to_none=True)
            if not self.freeze_lora:
                self.model.train()
            self.localizer.train()

    def _optimizer_step(
        self, family: str, loss_value: float, parts: dict[str, tuple[float, int]],
    ) -> None:
        assert self.opt_loc is not None and self.sched_loc is not None
        saw_loc = "localizer" in parts and float(self.args.localizer_weight) != 0.0
        saw_lora = (not self.freeze_lora) and self.opt_lora is not None and "lm" in parts
        gn_lora = 0.0
        if saw_lora:
            gn_lora = float(torch.nn.utils.clip_grad_norm_(
                self._lora_params, float(self.args.max_grad_norm),
            ))
            self._finite(gn_lora, "grad_norm")
        gn_loc = 0.0
        if saw_loc:
            gn_loc = float(torch.nn.utils.clip_grad_norm_(
                self._loc_params, float(self.args.localizer_clip),
            ))
            self._finite(gn_loc, "localizer_grad_norm")
        if saw_lora and self.opt_lora is not None and self.sched_lora is not None:
            self.opt_lora.step()
            self.sched_lora.step()
            self.opt_lora.zero_grad(set_to_none=True)
        if saw_loc:
            self.opt_loc.step()
            self.sched_loc.step()
            self.opt_loc.zero_grad(set_to_none=True)
        self.step += 1
        self._log_step(family, loss_value, gn_lora, gn_loc, parts)

    def _log_step(
        self,
        family: str,
        loss_value: float,
        gn_lora: float,
        gn_loc: float,
        parts: dict[str, tuple[float, int]],
    ) -> None:
        assert self.tlog is not None and self.sched_loc is not None
        for key, (total, n) in parts.items():
            if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                raise RuntimeError(f"task {key} has count {n!r}")
            if not math.isfinite(total):
                raise RuntimeError(f"non-finite task {key}: {total}")
            self._win_sum[key] = self._win_sum.get(key, 0.0) + float(total) * n
            self._win_n[key] = self._win_n.get(key, 0) + n
        lr = 0.0 if self.sched_lora is None else float(self.sched_lora.get_last_lr()[0])
        loc_lrs = self.sched_loc.get_last_lr()
        loc_lr = float(loc_lrs[0])
        v_std_lr = float(loc_lrs[1]) if len(loc_lrs) > 1 else loc_lr
        record = {
            "step": self.step,
            "loss": loss_value,
            "lr": lr,
            "localizer_lr": loc_lr,
            "v_std_lr": v_std_lr,
            "grad_norm": gn_lora,
            "grad_norm_localizer": gn_loc,
            "family": family,
            "tasks": {key: round(total, 4) for key, (total, _n) in parts.items()},
            "task_n": {key: n for key, (_total, n) in parts.items()},
        }
        self.tlog.last_step(record)
        if self.step % int(self.args.log_steps) == 0:
            means = {
                key: self._win_sum[key] / self._win_n[key] for key in self._win_sum
            }
            window = {
                **record,
                "tasks": {key: round(value, 4) for key, value in means.items()},
                "task_n": dict(self._win_n),
                "task_scope": "window",
            }
            self.tlog.step(window)
            extra = ""
            if "H_win_rate" in means:
                extra = (
                    f" | H win={means['H_win_rate']:.3f} "
                    f"mu_win={means.get('H_mu_win', 0.0):.3f} "
                    f"sigma={means.get('H_sigma', 0.0):.4f} "
                    f"mark={means.get('H_mark_rate', 0.0):.2f}"
                )
            logger.info(
                "step %d %s loss %.4f lr %.3g loc %.3g std_lr %.3g grad %.3f loc_grad %.3f%s",
                self.step, family, loss_value, lr, loc_lr, v_std_lr, gn_lora, gn_loc, extra,
            )
            self._win_sum.clear()
            self._win_n.clear()

    def _flush_window(self) -> None:
        if not self._win_sum or self.tlog is None:
            return
        means = {key: self._win_sum[key] / self._win_n[key] for key in self._win_sum}
        self.tlog.step({
            "step": self.step,
            "tasks": {key: round(value, 4) for key, value in means.items()},
            "task_n": dict(self._win_n),
            "task_scope": "window",
        })
        self._win_sum.clear()
        self._win_n.clear()

    def _bench_rate(self) -> float:
        keys = [key for key in FAMILY_ORDER if key in self.mix]
        for key in keys:
            self._bench_once(key)
        per_key: dict[str, float] = {}
        for key in keys:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(2):
                self._bench_once(key)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_key[key] = (time.perf_counter() - started) / 2.0
        # One Family H optimizer step runs ``mark_batch_size`` rollouts and is
        # picked with ``step_mix["H"]`` so the cosine horizon matches real steps/s.
        expected_s = sum(
            float(self.step_mix[key])
            * (float(self.mark_batch_size) * per_key[key] if key == "H" else per_key[key])
            for key in keys
        )
        if expected_s <= 0.0:
            raise RuntimeError("bench timer did not advance")
        return 1.0 / expected_s

    def _bench_once(self, family: str) -> None:
        assert self.embedder is not None and self.opt_loc is not None
        if family == "H":
            self._bench_mark_wall()
            return
        path: Path | None = None
        try:
            loss, path, _parts = self._example_loss(family)
            self._finite(float(loss.detach()), "loss")
            loss.backward()
        finally:
            self.embedder.clear_pending()
            if path is not None:
                path.unlink(missing_ok=True)
            if self.opt_lora is not None:
                self.opt_lora.zero_grad(set_to_none=True)
            self.opt_loc.zero_grad(set_to_none=True)

    def _discard_tap(self) -> None:
        if self.tap is not None and self.tap._captured is not None:
            self.tap.take()

    def _write_start(self, rate: float | None) -> None:
        assert self.tlog is not None
        payload = {
            **vars(self.args),
            "mixture": self.mix,
            "step_mixture": self.step_mix,
            "families": [
                {
                    "key": spec.key, "stage": spec.stage, "default_weight": spec.weight,
                    "inject": spec.inject, "prompt_readout": spec.prompt_readout,
                }
                for spec in FAMILIES
            ],
            "cosine_steps": self.cosine_steps,
            "steps_per_s": rate,
            "start_dir": str(self.start_dir),
            "hours": self._hours,
            "trainer": "s2_weekend",
        }
        self.tlog.write_config(payload)
        self.tlog.event(
            "start",
            step=self.step,
            cosine_steps=self.cosine_steps,
            steps_per_s=rate,
            mixture=self.mix,
            step_mixture=self.step_mix,
            mark_batch_size=self.mark_batch_size,
            start=str(self.start_dir),
            hours=self._hours,
        )

    def _write_save(self, dest: Path, reason: str) -> None:
        assert self.model is not None and self.localizer is not None and self.embedder is not None
        if dest.resolve() == self.start_dir.resolve():
            raise RuntimeError(f"refusing to overwrite the start checkpoint {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        gemma = dest / "gemma"
        gemma.mkdir(parents=True, exist_ok=True)
        self._save_gemma(gemma)
        write_readout(dest, self.localizer, self.embedder, KEPT_LAYER)
        shutil.copy2(self.start_dir / "s1.pt", dest / "s1.pt")
        signal_name = None
        if reason == "signal" and self._signal:
            try:
                signal_name = signal.Signals(int(self._signal)).name
            except ValueError:
                signal_name = f"SIG{self._signal}"
        _write_json_atomic(dest / "train_meta.json", {
            "trainer": "s2_weekend",
            "start": self.args.start,
            "step": self.step,
            "mixture": self.mix,
            "cosine_steps": self.cosine_steps,
            "reason": reason,
            "signal": signal_name,
            "kept_layer": KEPT_LAYER,
            "model_key": self.spec.key,
            "format": "peft",
            "lr": 0.0 if self.freeze_lora else self.args.lr,
            "localizer_lr": self.args.localizer_lr,
            "v_std_lr": self.args.v_std_lr,
            "freeze_lora": self.freeze_lora,
        })
        logger.info("saved %s (%s) step %d", dest, reason, self.step)

    def _save_gemma(self, path: Path) -> None:
        from peft import PeftModel

        assert self.model is not None
        if not isinstance(self.model, PeftModel):
            raise RuntimeError("weekend trainer expected a PEFT Gemma")
        self.model.set_adapter("default")
        kwargs: dict[str, Any] = {}
        if "selected_adapters" in inspect.signature(self.model.save_pretrained).parameters:
            kwargs["selected_adapters"] = ["default"]
        self.model.save_pretrained(path, **kwargs)
        write_gemma_meta(path, self.spec, "peft")


def _supervise(argv: list[str]) -> int:
    label = _argv_value(argv, "--label") or "joint_v1"
    child = list(argv)
    if "--no-supervise" not in child:
        child.append("--no-supervise")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "neural_net.s2_weekend_train", *child],
    )
    forwarded: list[int] = []

    def _forward(signum: int, _frame: Any) -> None:
        forwarded.append(int(signum))
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGTERM, _forward)
    signal.signal(signal.SIGINT, _forward)
    rc = proc.wait()
    name = _signal_name(rc)
    if name is None and forwarded:
        try:
            name = signal.Signals(forwarded[-1]).name
        except ValueError:
            name = f"SIG{forwarded[-1]}"
    record = {
        "label": label,
        "pid": proc.pid,
        "exit_code": rc,
        "signal": name,
        "dmesg": _dmesg_oom_lines(proc.pid),
    }
    out = Path("logs") / f"train_{label}_supervise.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out, record)
    print(
        f"supervise: child {proc.pid} exit {rc} signal {name} -> {out}",
        flush=True,
    )
    return rc if rc >= 0 else 128 + (-rc)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="localizer_finetuned_v1")
    parser.add_argument("--label", default="joint_v1")
    parser.add_argument(
        "--monday", action="store_true",
        help="Stop at Monday 08:00 America/New_York. Mutually exclusive with --hours.",
    )
    parser.add_argument("--hours", type=float, default=0.0)
    parser.add_argument(
        "--cosine-steps", type=int, default=0,
        help="Optimizer-step horizon. 0 measures it from the startup bench.",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--localizer-lr", type=float, default=1e-4)
    parser.add_argument("--v-std-lr", type=float, default=3e-4)
    parser.add_argument(
        "--freeze-lora", action="store_true",
        help="Freeze Gemma LoRA across all families (Localizer-only training; "
             "automatically drops LoRA-only family F).",
    )
    parser.add_argument("--localizer-weight", type=float, default=1.0)
    parser.add_argument("--cell-ce-weight", type=float, default=0.5)
    parser.add_argument("--localizer-clip", type=float, default=1.0)
    parser.add_argument("--lr-floor", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=0.1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=2000)
    parser.add_argument("--eval-hours", type=float, default=12.0)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mix", default=None, help=mix_help())
    parser.add_argument("--mark-k", type=int, default=DEFAULT_MARK_K)
    parser.add_argument("--mark-batch-size", type=int, default=DEFAULT_MARK_BATCH_SIZE)
    parser.add_argument("--mark-ppo-epochs", type=int, default=DEFAULT_MARK_PPO_EPOCHS)
    parser.add_argument("--mark-clip-eps", type=float, default=DEFAULT_MARK_CLIP_EPS)
    parser.add_argument("--mark-kl-stop", type=float, default=DEFAULT_MARK_KL_STOP)
    parser.add_argument("--mark-explore-beta", type=float, default=DEFAULT_MARK_EXPLORE_BETA)
    parser.add_argument("--mark-sigma-explore", type=float, default=DEFAULT_MARK_SIGMA_EXPLORE)
    parser.add_argument("--mark-tight-gamma", type=float, default=DEFAULT_MARK_TIGHT_GAMMA)
    parser.add_argument("--mark-sigma-tight", type=float, default=DEFAULT_MARK_SIGMA_TIGHT)
    parser.add_argument("--mark-s-weight", type=float, default=DEFAULT_MARK_S_WEIGHT)
    parser.add_argument("--mark-oob-weight", type=float, default=DEFAULT_MARK_OOB_WEIGHT)
    parser.add_argument(
        "--mark-winner-ce-weight", type=float, default=DEFAULT_MARK_WINNER_CE_WEIGHT,
    )
    parser.add_argument("--mark-temperature", type=float, default=DEFAULT_MARK_TEMPERATURE)
    parser.add_argument("--mark-max-new-tokens", type=int, default=DEFAULT_MARK_MAX_NEW_TOKENS)
    parser.add_argument("--no-supervise", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if not args.no_supervise:
        raise SystemExit(_supervise(sys.argv[1:]))
    configure_logging()
    if args.grad_accum != 1:
        raise SystemExit("--grad-accum must be 1")
    if args.monday == (args.hours > 0.0):
        raise SystemExit("pass exactly one of --monday and --hours")
    if args.lr <= 0.0 or args.localizer_lr <= 0.0 or args.v_std_lr <= 0.0:
        raise SystemExit("learning rates must be positive")
    if (
        args.mark_k < 1
        or args.mark_batch_size < 1
        or args.mark_ppo_epochs < 1
        or args.mark_max_new_tokens < 1
    ):
        raise SystemExit(
            "--mark-k, --mark-batch-size, --mark-ppo-epochs, --mark-max-new-tokens must be >= 1"
        )
    if args.mark_oob_weight < 0.0 or args.mark_winner_ce_weight < 0.0:
        raise SystemExit("--mark-oob-weight and --mark-winner-ce-weight must be >= 0")
    if args.mark_clip_eps <= 0.0 or args.mark_kl_stop <= 0.0:
        raise SystemExit("--mark-clip-eps and --mark-kl-stop must be positive")
    if args.mark_sigma_explore <= 0.0 or args.mark_sigma_tight <= 0.0:
        raise SystemExit("--mark-sigma-explore and --mark-sigma-tight must be positive")
    if args.mark_temperature < 0.0:
        raise SystemExit("--mark-temperature must be >= 0")
    if args.save_steps < 1:
        raise SystemExit("--save-steps must be positive")
    if args.eval_hours <= 0.0:
        raise SystemExit("--eval-hours must be positive")
    if args.cosine_steps < 0:
        raise SystemExit("--cosine-steps must be >= 0")
    if args.warmup_ratio < 0.0 or args.lr_floor < 0.0 or args.lr_floor > 1.0:
        raise SystemExit("--warmup-ratio must be >= 0 and --lr-floor must be in [0, 1]")
    if args.monday:
        monday = _hours_until_monday()
        if monday is None:
            raise SystemExit("Monday 08:00 America/New_York has already passed")
        _target, hours = monday
        if hours <= 0.0:
            raise SystemExit("Monday 08:00 America/New_York has already passed")
    else:
        hours = float(args.hours)
    trainer = WeekendTrainer(args)
    trainer.deadline = time.monotonic() + hours * 3600.0
    trainer._hours = float(hours)
    signal.signal(signal.SIGTERM, trainer._on_signal)
    signal.signal(signal.SIGINT, trainer._on_signal)
    try:
        trainer.load()
        trainer.evaluate()
        if trainer._stop:
            trainer.save("signal")
            return
        if time.monotonic() >= trainer.deadline:
            trainer.save("monday" if args.monday else "hours")
            return
        trainer.prepare_horizon()
        if trainer._stop:
            trainer.save("signal")
            return
        trainer.save("eval")
        trainer.train()
    except BaseException as exc:
        if trainer.tlog is not None and not isinstance(exc, KeyboardInterrupt):
            oom = _is_cuda_oom(exc)
            trainer.tlog.record_crash(
                exc, step=trainer.step, **({"tag": "cuda_oom"} if oom else {}),
            )
            if oom:
                trainer.tlog.event("cuda_oom", step=trainer.step, error=str(exc)[:500])
        if trainer.model is not None and not isinstance(exc, KeyboardInterrupt):
            try:
                trainer.save("crash")
            except Exception:
                logger.error("crash snapshot failed\n%s", traceback.format_exc())
        if isinstance(exc, KeyboardInterrupt) and trainer.model is not None:
            trainer._signal = int(signal.SIGINT)
            try:
                trainer.save("signal")
            except Exception:
                logger.error("signal snapshot failed\n%s", traceback.format_exc())
        raise
    finally:
        try:
            trainer._flush_window()
        except Exception:
            logger.error("task-window flush failed\n%s", traceback.format_exc())
        trainer.close()


if __name__ == "__main__":
    main()
