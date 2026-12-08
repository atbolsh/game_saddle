"""S1 and S2 together.

generate / batched_generate freeze one frame for S2 and decode until
eos, a reply that ends with ``[MOVE]``, or a reply that ends with
``[END_GAME]``. S1 stays dormant. A reply that closes ``[MOVE]`` ends
immediately; ``v`` is the Localizer output at the token that completed
``[MOVE]``, and ``run_s1_window`` steps the live game toward that
point for ``S1_WINDOW_SECONDS`` or ``S1_NOOP_STOP`` consecutive noops,
and also stops if the agent exits. ``[END_GAME]`` ends the reply and
does not wake S1.

Each reply is one object in a jsonl log: the text, the tokens, and,
when the reply closed ``[MOVE]``, the S1 action list. ``replay_frames``
rebuilds the window from the recorded actions. The engine is
deterministic, so no frames are stored.

Equal prompt lengths share a prefill. Mixed lengths are separate
cohorts and are stacked with ``stack_equal_length`` (no left pad).

``gaze_replay`` hands a prompt the gaze stored with the replies it
recalls: those prompt tokens carry a coordinate code during the prefill
(:mod:`neural_net.gaze_replay`). Every result carries the trace of its
own reply (``GenerateResult.gaze``) for the caller to store.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image

from agent.model import LONG_PREFILL_GPU_BATCH, LONG_PREFILL_TOKENS, stack_equal_length
from game.discreteEngine import discreteGame
from neural_net.gaze_replay import GazeReplay, plan_prompt_codes, reply_trace
from neural_net.oracle import ACTIONS
from neural_net.paths import weights_root
from neural_net.render import WallCache, apply_primitive, canonical_frame, draw_mark, pose
from neural_net.s1 import S1
from neural_net.s2 import GemmaS2

logger = logging.getLogger(__name__)

S1_WINDOW_SECONDS = 10.0
S1_NOOP_STOP = 20
DEFAULT_MAX_MARKS = 8


@dataclass
class MoveRecord:
    """One S1 window. ``start_settings`` is the board before the first step."""

    start_settings: dict[str, Any]
    v: list[float]
    actions: list[str]
    collected: int
    exited: bool
    n_steps: int
    elapsed: float
    stopped_by: str


@dataclass
class GenerateResult:
    text: str
    n_tokens: int
    n_s1_steps: int
    log_path: str
    moved: bool
    ended: bool
    v: list[float] | None
    move: MoveRecord | None
    # ``(sx, sy, vx, vy)`` read at the last prompt token: the code the
    # first reply token carried.
    prefill: list[float] | None = None
    # The reply's gaze trace (``gaze_replay.reply_trace``), or None when
    # the reply is empty or its tokens do not rebuild its text.
    gaze: dict[str, Any] | None = None
    # How many prompt tokens carried a replayed code.
    n_replayed: int = 0
    # Active ``[MARK]`` point ``[x, y]`` persisting after this turn, or None
    # when no mark was active or ``[MOVE]`` cleared it.
    mark: list[float] | None = None
    # All ``[MARK]`` points placed during this reply, in order.
    marks: list[list[float]] = field(default_factory=list)
    # Final token's ``v`` read (fallback for non-move tasks without a mark).
    final_v: list[float] | None = None
    # User-only Localizer std metadata (never placed in ``text`` or NAMS).
    sampled_v: bool = True
    v_std_override: float | None = None
    v_std: float | None = None
    v_std_range: tuple[float, float] | None = None

    @property
    def effective_v(self) -> list[float] | None:
        """The ``v`` point any downstream consumer should use.

        Prefers the ``v`` sent on ``[MOVE]`` (which already uses any active
        ``[MARK]``), else the active ``[MARK]`` point, else ``final_v``.
        """
        if self.moved and self.v is not None:
            return list(self.v)
        if self.mark is not None:
            return list(self.mark)
        if self.final_v is not None:
            return list(self.final_v)
        return None


class S1S2:
    """One actor and one decider. No forward method; step s1 and s2
    yourself if you want a custom loop. Both are public attributes.

    ``save`` writes a ``save_all`` directory plus ``s1.pt``. ``load``
    reads that directory back. Assembled checkpoints live under
    ``weights/full/``.
    """

    def __init__(
        self,
        s1: S1 | None = None,
        s2: GemmaS2 | None = None,
        *,
        model_key: str = "gemma-4-12b",
        checkpoint: str | None = None,
    ) -> None:
        self.s1 = s1 if s1 is not None else S1()
        self.s2 = s2 if s2 is not None else GemmaS2(model_key, checkpoint)

    def save(self, path: str | Path) -> Path:
        """Write this pair into ``path``: Gemma, the readout, and ``s1.pt``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.s2.save_all(path)
        self.s1.save(path / "s1.pt")
        return path

    @classmethod
    def load(cls, path: str | Path, *, model_key: str = "gemma-4-12b") -> S1S2:
        """Load a directory written by :meth:`save`.

        The Gemma slice and the readout go through ``GemmaS2.load_all``.
        ``s1.pt`` is an ``S1`` state dict.
        """
        path = Path(path)
        s1_path = path / "s1.pt"
        if not s1_path.is_file():
            raise FileNotFoundError(f"S1S2.load: missing {s1_path}")
        s2 = GemmaS2(model_key)
        s2.load_all(path)
        s1 = S1()
        s1.load_weights(s1_path)
        return cls(s1=s1, s2=s2)

    def generate(
        self,
        game: discreteGame,
        prompt: str | list[dict],
        *,
        max_new_tokens: int | None = None,
        log_path: str | Path | None = None,
        on_token=None,
        describe: Callable[[int, GenerateResult], dict[str, Any] | None] | None = None,
        gaze_replay: GazeReplay | None = None,
        active_mark: Sequence[float] | None = None,
        max_marks: int = DEFAULT_MAX_MARKS,
    ) -> GenerateResult:
        return self.batched_generate(
            [game],
            [prompt],
            max_new_tokens=max_new_tokens,
            log_path=log_path,
            on_token=on_token,
            describe=describe,
            gaze_replay=None if gaze_replay is None else [gaze_replay],
            active_marks=None if active_mark is None else [active_mark],
            max_marks=max_marks,
        )[0]

    def batched_generate(
        self,
        games: list[discreteGame],
        prompts: list[str | list[dict]],
        *,
        max_new_tokens: int | None = None,
        log_path: str | Path | None = None,
        on_token=None,
        describe: Callable[[int, GenerateResult], dict[str, Any] | None] | None = None,
        gaze_replay: list[GazeReplay | None] | None = None,
        active_marks: list[Sequence[float] | None] | None = None,
        max_marks: int = DEFAULT_MAX_MARKS,
    ) -> list[GenerateResult]:
        """``gaze_replay`` is one entry per prompt (or None): the messages
        that prompt recalled, whose stored gaze its tokens then carry.

        ``active_marks`` is one persisted ``[MARK]`` point ``(x, y)`` per row
        (or None). When a reply emits ``[MARK]``, the mark replaces any earlier
        dot, the image slot is replaced with the blue-dot board, and the reply
        continues seamlessly. ``[MOVE]`` uses the active mark's ``v`` when one
        is set and clears it afterward.
        """
        if len(games) != len(prompts):
            raise ValueError(
                f"batched_generate: {len(games)} games vs {len(prompts)} prompts"
            )
        if gaze_replay is not None and len(gaze_replay) != len(prompts):
            raise ValueError(
                f"batched_generate: {len(gaze_replay)} gaze replays vs "
                f"{len(prompts)} prompts"
            )
        if active_marks is not None and len(active_marks) != len(prompts):
            raise ValueError(
                f"batched_generate: {len(active_marks)} active_marks vs "
                f"{len(prompts)} prompts"
            )
        if int(max_marks) < 0:
            raise ValueError(f"max_marks must be >= 0, got {max_marks}")
        if not games:
            return []
        self._ensure_loaded()
        initial_marks: list[list[float] | None] = [
            None if (active_marks is None or active_marks[i] is None)
            else _clamp_mark(active_marks[i])  # type: ignore[arg-type]
            for i in range(len(games))
        ]
        base_frames = [canonical_frame(game) for game in games]
        log_file = _open_log(log_path)
        try:
            encoded = [
                self.s2.vl.encode_messages(
                    _replace_image(
                        prompt,
                        _frame_to_image(
                            base_frame,
                            initial_mark,
                            float(game.settings.gold_r),
                        ),
                    )
                    if initial_mark is not None
                    else _messages(
                        prompt,
                        _frame_to_image(
                            base_frame,
                            None,
                            float(game.settings.gold_r),
                        ),
                    )
                )
                for game, prompt, base_frame, initial_mark in zip(
                    games, prompts, base_frames, initial_marks,
                )
            ]
            lens = [int(row["input_ids"].shape[1]) for row in encoded]
            tokenizer = getattr(self.s2.vl.processor, "tokenizer", self.s2.vl.processor)
            plans: list[tuple[list[int], list[list[float]]]] = [
                plan_prompt_codes(
                    tokenizer,
                    row["input_ids"][0].tolist(),
                    None if gaze_replay is None else gaze_replay[index],
                )
                for index, row in enumerate(encoded)
            ]
            results: list[GenerateResult | None] = [None] * len(games)
            # Rows of one cohort share a prompt length and a code count,
            # so the codes stack without padding.
            for cohort in _cohorts(lens, [len(plan[0]) for plan in plans]):
                sub = self._run_cohort(
                    [games[i] for i in cohort],
                    stack_equal_length([encoded[i] for i in cohort]),
                    max_new_tokens=max_new_tokens,
                    log_file=log_file,
                    row_ids=cohort,
                    on_token=on_token,
                    user_texts=[_prompt_text(prompts[i]) for i in cohort],
                    describe=describe,
                    prompt_codes=[plans[i] for i in cohort],
                    prompts=[prompts[i] for i in cohort],
                    base_frames=[base_frames[i] for i in cohort],
                    initial_marks=[initial_marks[i] for i in cohort],
                    max_marks=int(max_marks),
                )
                for index, result in zip(cohort, sub):
                    results[index] = result
            if any(result is None for result in results):
                raise RuntimeError("batched_generate: a cohort produced no result")
            return list(results)  # type: ignore[arg-type]
        finally:
            log_file.close()

    def _ensure_loaded(self) -> None:
        if self.s2.vl.model is None or self.s2.localizer is None:
            self.s2.load()
        device = next(self.s2.vl.model.parameters()).device
        self.s1.to(device)
        self.s1.eval()

    def _row_v_std(self, row: int) -> float | None:
        tensor = getattr(self.s2, "last_v_std", None)
        if tensor is None:
            return None
        return round(float(tensor[row, 0].detach().float().cpu()), 6)

    def _reprefill_marked_row(
        self,
        *,
        prompt: str | list[dict],
        base_frame: np.ndarray,
        mark: list[float],
        gold_r: float,
        generated_ids: list[int],
        prompt_plan: tuple[list[int], list[list[float]]] | None,
        prefill_read: list[float],
        tokens_so_far: list[dict[str, Any]],
        device: torch.device,
    ) -> tuple[torch.Tensor, int, Any]:
        """Replace the prompt's image slot with the marked board and re-prefill
        through ``generated_ids``, replaying prompt and reply coordinate codes."""
        marked_image = _frame_to_image(base_frame, mark, gold_r)
        replaced_messages = _replace_image(prompt, marked_image)
        new_encoded = self.s2.vl.encode_messages(replaced_messages)
        new_prompt_len = int(new_encoded["input_ids"].shape[1])
        continued = _extend_encoded_with_reply(new_encoded, generated_ids)
        cont_codes = _combined_continuation_codes(
            prompt_plan, new_prompt_len, prefill_read, tokens_so_far, device,
        )
        logits, _coords, past = self.s2.prefill(continued, prompt_codes=cont_codes)
        return logits, int(continued["input_ids"].shape[1]), past

    def _continue_marked_row(
        self,
        *,
        game: discreteGame,
        prompt: str | list[dict],
        base_frame: np.ndarray,
        prompt_plan: tuple[list[int], list[list[float]]] | None,
        prefill_read: list[float],
        generated_ids: list[int],
        tokens_so_far: list[dict[str, Any]],
        active_mark: list[float],
        marks: list[list[float]],
        mark_count: int,
        last_mark_end: int,
        prev_coords: torch.Tensor,
        limit: int,
        max_marks: int,
        sampling: dict,
        eos: set[int],
        tokenizer: Any,
        device: torch.device,
        row_id: int,
        on_token,
    ) -> tuple[bool, bool, list[float] | None, list[float] | None]:
        """Finish decoding one row after a ``[MARK]`` pause in a multi-row cohort."""
        from agent.modes import ends_with_end_game, ends_with_move

        moved = False
        ended = False
        move_v: list[float] | None = None
        cur_mark: list[float] | None = list(active_mark)
        remaining = limit - len(generated_ids)
        if remaining <= 0:
            return moved, ended, move_v, cur_mark

        gold_r = float(game.settings.gold_r)
        logits, seq_len, past = self._reprefill_marked_row(
            prompt=prompt,
            base_frame=base_frame,
            mark=cur_mark,
            gold_r=gold_r,
            generated_ids=generated_ids,
            prompt_plan=prompt_plan,
            prefill_read=prefill_read,
            tokens_so_far=tokens_so_far,
            device=device,
        )
        row_prev_coords = prev_coords
        for step in range(remaining):
            token_ids = _sample(logits, sampling)
            tid = int(token_ids[0])
            generated_ids.append(tid)
            logits, coords, past = self.s2.decode(
                token_ids, past, seq_len, prev_coords=row_prev_coords,
            )
            seq_len += 1
            row_prev_coords = coords
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            s_xy, v_xy = _split_coords(coords[0])
            v_std_val = self._row_v_std(0)
            move_close = ends_with_move(text)
            end_close = ends_with_end_game(text)
            mark_close, last_mark_end = _new_mark_close(text, last_mark_end)
            token: dict[str, Any] = {
                "piece": piece,
                "s": s_xy,
                "v": v_xy,
                "eos": tid in eos,
                "move_close": move_close,
                "end_close": end_close,
                "mark_close": mark_close,
            }
            if v_std_val is not None:
                token["v_std"] = v_std_val
            tokens_so_far.append(token)
            if on_token is not None:
                on_token({"row": row_id, **token})
            if move_close:
                moved = True
                move_v = _resolve_move_v(cur_mark, v_xy)
                cur_mark = None
                break
            if end_close:
                ended = True
                break
            if tid in eos:
                break
            if mark_close:
                if mark_count >= max_marks:
                    logger.warning(
                        "row %d hit max_marks=%d; ignoring further [MARK]",
                        row_id, max_marks,
                    )
                    continue
                pt = _clamp_mark(v_xy)
                cur_mark = pt
                marks.append(pt)
                mark_count += 1
                if step + 1 < remaining:
                    logits, seq_len, past = self._reprefill_marked_row(
                        prompt=prompt,
                        base_frame=base_frame,
                        mark=cur_mark,
                        gold_r=gold_r,
                        generated_ids=generated_ids,
                        prompt_plan=prompt_plan,
                        prefill_read=prefill_read,
                        tokens_so_far=tokens_so_far,
                        device=device,
                    )
        return moved, ended, move_v, cur_mark

    def _run_cohort(
        self,
        games: list[discreteGame],
        encoded: dict[str, Any],
        *,
        max_new_tokens: int | None,
        log_file,
        row_ids: list[int],
        on_token=None,
        user_texts: list[str | None],
        describe: Callable[[int, GenerateResult], dict[str, Any] | None] | None,
        prompt_codes: list[tuple[list[int], list[list[float]]]] | None = None,
        prompts: list[str | list[dict]] | None = None,
        base_frames: list[np.ndarray] | None = None,
        initial_marks: list[list[float] | None] | None = None,
        max_marks: int = DEFAULT_MAX_MARKS,
    ) -> list[GenerateResult]:
        from agent.config import CONFIG
        from agent.modes import ends_with_end_game, ends_with_move

        limit = CONFIG.max_new_tokens if max_new_tokens is None else max_new_tokens
        if limit < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {limit}")
        if len(user_texts) != len(games):
            raise ValueError(
                f"user_texts has {len(user_texts)} rows, games has {len(games)}"
            )
        sampling = self.s2.vl._sampling_kwargs()
        eos = _eos_ids(self.s2.vl)
        tokenizer = getattr(self.s2.vl.processor, "tokenizer", self.s2.vl.processor)
        device = next(self.s2.vl.model.parameters()).device

        batch = len(games)
        if base_frames is None:
            base_frames = [canonical_frame(game) for game in games]
        if initial_marks is None:
            initial_marks = [None] * batch
        prompt_len = int(encoded["input_ids"].shape[1])
        logger.info("S1S2 cohort rows=%s prompt_tokens=%d", row_ids, prompt_len)

        codes, n_replayed = _stack_prompt_codes(prompt_codes, batch, device)
        logits, prev_coords, past = self.s2.prefill(encoded, prompt_codes=codes)
        prefill_reads = [
            [round(float(v), 6) for v in prev_coords[row].detach().float().cpu()]
            for row in range(batch)
        ]
        seq_len = prompt_len
        generated: list[list[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        moved = [False] * batch
        ended = [False] * batch
        move_v: list[list[float] | None] = [None] * batch
        active_mark: list[list[float] | None] = [
            None if m is None else list(m) for m in initial_marks
        ]
        marks: list[list[list[float]]] = [[] for _ in range(batch)]
        mark_count = [0] * batch
        last_mark_end = [0] * batch
        paused_for_mark = [False] * batch
        paused_coords: list[torch.Tensor | None] = [None] * batch
        records: list[MoveRecord | None] = [None] * batch
        tokens: list[list[dict[str, Any]]] = [[] for _ in range(batch)]
        log_path = log_file.name

        eos_feed = min(eos)
        for token_index in range(limit):
            token_ids = _sample(logits, sampling)
            include = [not flag for flag in finished]
            for row in range(batch):
                if not include[row]:
                    token_ids[row] = eos_feed
                    continue
                generated[row].append(int(token_ids[row]))
            logits, coords, past = self.s2.decode(
                token_ids, past, seq_len, prev_coords=prev_coords,
            )
            seq_len += 1
            prev_coords = coords
            reprefill_single = False
            for row in range(batch):
                if not include[row]:
                    continue
                tid = generated[row][-1]
                text = tokenizer.decode(generated[row], skip_special_tokens=True)
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                s_xy, v_xy = _split_coords(coords[row])
                v_std_val = self._row_v_std(row)
                move_close = ends_with_move(text)
                end_close = ends_with_end_game(text)
                mark_close, last_mark_end[row] = _new_mark_close(
                    text, last_mark_end[row],
                )
                token: dict[str, Any] = {
                    "piece": piece,
                    "s": s_xy,
                    "v": v_xy,
                    "eos": tid in eos,
                    "move_close": move_close,
                    "end_close": end_close,
                    "mark_close": mark_close,
                }
                if v_std_val is not None:
                    token["v_std"] = v_std_val
                tokens[row].append(token)
                if on_token is not None:
                    on_token({"row": row_ids[row], **token})
                if move_close:
                    finished[row] = True
                    moved[row] = True
                    move_v[row] = _resolve_move_v(active_mark[row], v_xy)
                    active_mark[row] = None
                elif end_close:
                    finished[row] = True
                    ended[row] = True
                elif tid in eos:
                    finished[row] = True
                elif mark_close:
                    if mark_count[row] >= max_marks:
                        logger.warning(
                            "row %d hit max_marks=%d; ignoring further [MARK]",
                            row_ids[row], max_marks,
                        )
                    else:
                        pt = _clamp_mark(v_xy)
                        active_mark[row] = pt
                        marks[row].append(pt)
                        mark_count[row] += 1
                        if prompts is None:
                            raise RuntimeError(
                                "_run_cohort: [MARK] requires prompts to re-prefill"
                            )
                        if batch == 1:
                            if token_index + 1 < limit:
                                reprefill_single = True
                        else:
                            finished[row] = True
                            paused_for_mark[row] = True
                            paused_coords[row] = coords[row:row + 1].detach().clone()
            if reprefill_single:
                assert prompts is not None and active_mark[0] is not None
                logits, seq_len, past = self._reprefill_marked_row(
                    prompt=prompts[0],
                    base_frame=base_frames[0],
                    mark=active_mark[0],
                    gold_r=float(games[0].settings.gold_r),
                    generated_ids=generated[0],
                    prompt_plan=None if prompt_codes is None else prompt_codes[0],
                    prefill_read=prefill_reads[0],
                    tokens_so_far=tokens[0],
                    device=device,
                )
            if all(finished):
                break

        for row in range(batch):
            if not paused_for_mark[row]:
                continue
            assert prompts is not None
            assert active_mark[row] is not None and paused_coords[row] is not None
            r_moved, r_ended, r_move_v, r_mark = self._continue_marked_row(
                game=games[row],
                prompt=prompts[row],
                base_frame=base_frames[row],
                prompt_plan=None if prompt_codes is None else prompt_codes[row],
                prefill_read=prefill_reads[row],
                generated_ids=generated[row],
                tokens_so_far=tokens[row],
                active_mark=active_mark[row],
                marks=marks[row],
                mark_count=mark_count[row],
                last_mark_end=last_mark_end[row],
                prev_coords=paused_coords[row],
                limit=limit,
                max_marks=max_marks,
                sampling=sampling,
                eos=eos,
                tokenizer=tokenizer,
                device=device,
                row_id=row_ids[row],
                on_token=on_token,
            )
            moved[row] = r_moved
            ended[row] = r_ended
            move_v[row] = r_move_v
            active_mark[row] = r_mark

        for row in range(batch):
            if not moved[row] or move_v[row] is None:
                continue
            records[row] = run_s1_window(
                self.s1,
                games[row],
                move_v[row],
                device=device,
                row_id=row_ids[row],
            )

        sampled_v = bool(getattr(self.s2, "sample_v", True))
        v_std_override = getattr(self.s2, "v_std_override", None)
        results: list[GenerateResult] = []
        for row in range(batch):
            text = tokenizer.decode(
                generated[row], skip_special_tokens=True
            ).strip()
            final_v = list(tokens[row][-1]["v"]) if tokens[row] else None
            action_v_std, v_std_range = _summarize_v_std(tokens[row])
            result = GenerateResult(
                text=text,
                n_tokens=len(generated[row]),
                n_s1_steps=0 if records[row] is None else records[row].n_steps,
                log_path=log_path,
                moved=moved[row],
                ended=ended[row],
                v=move_v[row],
                move=records[row],
                prefill=prefill_reads[row],
                gaze=reply_trace(
                    tokenizer,
                    generated[row],
                    [list(token["s"]) + list(token["v"]) for token in tokens[row]],
                    prefill_reads[row],
                    text,
                ),
                n_replayed=n_replayed,
                mark=None if active_mark[row] is None else list(active_mark[row]),
                marks=[list(pt) for pt in marks[row]],
                final_v=final_v,
                sampled_v=sampled_v,
                v_std_override=v_std_override,
                v_std=action_v_std,
                v_std_range=v_std_range,
            )
            logger.info("S1S2 row=%d %s", row_ids[row], format_v_std(result))
            fields = _turn_fields(describe, row_ids[row], result)
            user_text = (
                fields["user_text"] if "user_text" in fields else user_texts[row]
            )
            _write_turn(
                log_file,
                turn_record(
                    round=fields.get("round"),
                    user_text=user_text,
                    text=result.text,
                    tokens=tokens[row],
                    move=records[row],
                    outcome=fields.get("outcome"),
                    prefill=prefill_reads[row],
                    replayed=(
                        None if prompt_codes is None
                        else [
                            [position, *coords]
                            for position, coords in zip(*prompt_codes[row])
                        ]
                    ),
                    mark=result.mark,
                    marks=result.marks,
                    sampled_v=sampled_v,
                    v_std=action_v_std,
                    v_std_range=v_std_range,
                ),
            )
            results.append(result)
        return results


def generate_s2_reply(
    s2: GemmaS2,
    game: discreteGame,
    prompt: str | list[dict],
    *,
    max_new_tokens: int | None = None,
) -> str:
    """One reply through the play prefill and decode.

    The Localizer reads ``s`` and ``v`` at each token, and the coordinate
    code is added to the next token's embedding, the same way
    :meth:`S1S2.generate` does. S1 is not constructed and does not step
    the board. Nothing is written to a gaze trace.
    """
    from agent.config import CONFIG
    from agent.modes import ends_with_end_game, ends_with_move

    if s2.vl.model is None or s2.localizer is None or s2.coord_embed is None:
        raise RuntimeError("GemmaS2 is not loaded")
    limit = CONFIG.max_new_tokens if max_new_tokens is None else max_new_tokens
    if limit < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {limit}")
    encoded = s2.vl.encode_messages(_messages(prompt, _frozen_image(game)))
    sampling = s2.vl._sampling_kwargs()
    eos = _eos_ids(s2.vl)
    tokenizer = getattr(s2.vl.processor, "tokenizer", s2.vl.processor)
    logits, prev_coords, past = s2.prefill(encoded)
    seq_len = int(encoded["input_ids"].shape[1])
    generated: list[int] = []
    for _step in range(limit):
        token_ids = _sample(logits, sampling)
        tid = int(token_ids[0])
        generated.append(tid)
        logits, coords, past = s2.decode(
            token_ids, past, seq_len, prev_coords=prev_coords,
        )
        seq_len += 1
        prev_coords = coords
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if ends_with_move(text) or ends_with_end_game(text) or tid in eos:
            break
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def run_s1_window(
    s1: S1,
    game: discreteGame,
    v: list[float] | tuple[float, float],
    *,
    device: torch.device,
    seconds: float = S1_WINDOW_SECONDS,
    noop_stop: int = S1_NOOP_STOP,
    emit=None,
    row_id: int = 0,
) -> MoveRecord:
    """Step ``game`` toward ``v`` until time, a noop streak, or exit.

    The clock is wall time. The noop counter resets on any other action.
    ``stopped_by`` is ``time``, ``noops``, or ``exit``.
    """
    from agent.game_io import game_to_settings_dict

    point = [float(v[0]), float(v[1])]
    if len(point) != 2:
        raise ValueError(f"v must be two numbers, got {len(v)}")
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    if noop_stop < 1:
        raise ValueError(f"noop_stop must be >= 1, got {noop_stop}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    s1.to(device)
    s1.eval()
    start_settings = game_to_settings_dict(game)
    cache = WallCache()
    xy = torch.tensor([point], dtype=torch.float32, device=device)
    actions: list[str] = []
    collected_total = 0
    noop_run = 0
    exited = False
    stopped = "time"
    started = time.perf_counter()
    while True:
        if time.perf_counter() - started >= seconds:
            stopped = "time"
            break
        if noop_run >= noop_stop:
            stopped = "noops"
            break
        images = _frames_tensor([cache.render(game)], device)
        with torch.inference_mode():
            logits = s1(images, xy)
        action = ACTIONS[int(torch.argmax(logits, dim=-1).item())]
        before = pose(game)
        collected = int(apply_primitive(game, action))
        after = pose(game)
        exited = bool(game.agent_exited())
        actions.append(action)
        collected_total += collected
        if action == "noop":
            noop_run += 1
        else:
            noop_run = 0
        if emit is not None:
            emit({
                "kind": "move",
                "row": row_id,
                "step": len(actions) - 1,
                "action": action,
                "v": [round(item, 6) for item in point],
                "collected": collected,
                "exited": exited,
                "before": before,
                "after": after,
            })
        if exited:
            stopped = "exit"
            break
        if noop_run >= noop_stop:
            stopped = "noops"
            break
    elapsed = time.perf_counter() - started
    record = MoveRecord(
        start_settings=start_settings,
        v=[round(item, 6) for item in point],
        actions=actions,
        collected=collected_total,
        exited=exited,
        n_steps=len(actions),
        elapsed=elapsed,
        stopped_by=stopped,
    )
    if emit is not None:
        emit({
            "kind": "window_end",
            "row": row_id,
            "stopped_by": record.stopped_by,
            "n_steps": record.n_steps,
            "elapsed": record.elapsed,
            "collected": record.collected,
            "exited": record.exited,
        })
    return record


def replay_frames(record: MoveRecord) -> Iterator[np.ndarray]:
    """Rebuild the window. Yields the start frame, then one frame per action."""
    from agent.game_io import game_from_settings_dict

    game = game_from_settings_dict(record.start_settings)
    cache = WallCache()
    yield cache.render(game)
    for action in record.actions:
        apply_primitive(game, action)
        yield cache.render(game)


def new_turns_path() -> Path:
    """A fresh ``weights/s1s2_runs/<stamp>/turns.jsonl``. The file is empty."""
    root = weights_root() / "s1s2_runs"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = root / stamp / "turns.jsonl"
    n = 2
    while path.exists():
        path = root / f"{stamp}_{n}" / "turns.jsonl"
        n += 1
    path.parent.mkdir(parents=True)
    path.touch()
    return path


def turn_record(
    *,
    round: int | None,
    user_text: str | None,
    text: str,
    tokens: list[dict[str, Any]],
    move: MoveRecord | None,
    outcome: dict[str, Any] | None,
    prefill: list[float] | None = None,
    replayed: list[list[float]] | None = None,
    mark: list[float] | None = None,
    marks: list[list[float]] | None = None,
    sampled_v: bool | None = None,
    v_std: float | None = None,
    v_std_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """One reply. ``s1`` is null when the reply did not end in ``[MOVE]``.

    ``prefill`` is ``(sx, sy, vx, vy)`` read at the last prompt token.
    ``replayed`` lists the prompt tokens that carried a stored gaze, as
    ``[position, sx, sy, vx, vy]``; null when the caller passed none.
    ``mark`` is the active ``[MARK]`` point persisting after the turn (null
    when none or cleared by ``[MOVE]``); ``marks`` lists every ``[MARK]``
    placed during the turn.
    """
    if round is not None and not isinstance(round, int):
        raise TypeError(f"round must be an int or null, got {type(round).__name__}")
    if user_text is not None and not isinstance(user_text, str):
        raise TypeError(
            f"user_text must be a string or null, got {type(user_text).__name__}"
        )
    if outcome is not None and not isinstance(outcome, dict):
        raise TypeError(
            f"outcome must be a dict or null, got {type(outcome).__name__}"
        )
    record: dict[str, Any] = {
        "round": round,
        "user_text": user_text,
        "text": text,
        "prefill": prefill,
        "replayed": replayed,
        "tokens": tokens,
        "s1": None if move is None else {
            "v": list(move.v),
            "actions": list(move.actions),
            "start_settings": move.start_settings,
            "collected": move.collected,
            "exited": move.exited,
            "n_steps": move.n_steps,
            "elapsed": move.elapsed,
            "stopped_by": move.stopped_by,
        },
        "outcome": outcome,
    }
    if mark is not None or marks:
        record["mark"] = None if mark is None else list(mark)
        record["marks"] = [] if not marks else [list(pt) for pt in marks]
    if sampled_v is not None or v_std is not None or v_std_range is not None:
        record["sampled_v"] = sampled_v
        record["v_std"] = v_std
        record["v_std_range"] = None if v_std_range is None else list(v_std_range)
    return record


def _turn_fields(describe, row: int, result: GenerateResult) -> dict[str, Any]:
    if describe is None:
        return {}
    fields = describe(row, result)
    if fields is None:
        return {}
    if not isinstance(fields, dict):
        raise TypeError(
            f"describe must return a dict or null, got {type(fields).__name__}"
        )
    return fields


def _write_turn(log_file, record: dict[str, Any]) -> None:
    log_file.write(json.dumps(record, separators=(",", ":")) + "\n")
    log_file.flush()
    os.fsync(log_file.fileno())


def _prompt_text(prompt: str | list[dict]) -> str | None:
    return prompt if isinstance(prompt, str) else None


def _open_log(log_path: str | Path | None):
    if log_path is None:
        path = new_turns_path()
    else:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a", encoding="utf-8")


def _split_coords(row: torch.Tensor) -> tuple[list[float], list[float]]:
    values = [round(float(v), 6) for v in row.detach().float().cpu()]
    if len(values) != 4:
        raise RuntimeError(
            f"coordinate head returned {len(values)} values, expected 4 (s, v)"
        )
    return values[0:2], values[2:4]


def _frames_tensor(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    stacked = np.ascontiguousarray(np.stack(frames, axis=0))
    tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device, non_blocking=device.type == "cuda")


def _cohorts(
    lens: list[int], n_codes: list[int] | None = None,
) -> Iterator[list[int]]:
    """    Equal token-length groups. Longs are chunked to the VRAM cap.

    Mixed lengths never share a prefill. Each cohort is stacked with
    ``stack_equal_length``. ``n_codes`` (replayed prompt codes per row)
    splits a length group further, so a cohort's codes stack unpadded.
    """
    by_key: dict[tuple[int, int], list[int]] = {}
    for index, length in enumerate(lens):
        extra = 0 if n_codes is None else int(n_codes[index])
        by_key.setdefault((length, extra), []).append(index)
    for (length, _extra), indices in by_key.items():
        cap = LONG_PREFILL_GPU_BATCH if length >= LONG_PREFILL_TOKENS else len(indices)
        for start in range(0, len(indices), cap):
            yield indices[start:start + cap]


def _stack_prompt_codes(
    prompt_codes: list[tuple[list[int], list[list[float]]]] | None,
    batch: int,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, int]:
    """``(coords [B, P, 4], positions [B, P])`` for ``GemmaS2.prefill``.

    None when no row replays anything. Every row of a cohort has the
    same number of positions (``_cohorts`` groups them that way).
    """
    if prompt_codes is None:
        return None, 0
    if len(prompt_codes) != batch:
        raise ValueError(
            f"prompt_codes has {len(prompt_codes)} rows, the cohort has {batch}"
        )
    counts = {len(positions) for positions, _coords in prompt_codes}
    if len(counts) != 1:
        raise RuntimeError(f"a cohort mixes prompt-code counts {sorted(counts)}")
    count = counts.pop()
    if count == 0:
        return None, 0
    positions = torch.tensor(
        [row[0] for row in prompt_codes], dtype=torch.long, device=device,
    )
    coords = torch.tensor(
        [row[1] for row in prompt_codes], dtype=torch.float32, device=device,
    )
    return (coords, positions), count


def _summarize_v_std(
    tokens: list[dict[str, Any]],
) -> tuple[float | None, tuple[float, float] | None]:
    """Return ``(action_v_std, (min_std, max_std))`` across one reply's tokens.

    The decisive action token is the last ``[MARK]`` token, else the ``[MOVE]``
    token, else the final token carrying ``v_std``.
    """
    vals = [float(t["v_std"]) for t in tokens if t.get("v_std") is not None]
    if not vals:
        return None, None
    v_range = (min(vals), max(vals))
    action: float | None = None
    for tok in reversed(tokens):
        if tok.get("mark_close") and tok.get("v_std") is not None:
            action = float(tok["v_std"])
            break
    if action is None:
        for tok in reversed(tokens):
            if tok.get("move_close") and tok.get("v_std") is not None:
                action = float(tok["v_std"])
                break
    if action is None:
        action = vals[-1]
    return action, v_range


def format_v_std(result: Any) -> str:
    """User-facing summary of the Localizer std used in a reply.

    Shown only to the user (UI / logs / stdout), never appended to the
    assistant message or stored in NAMS history.
    """
    sampled = bool(getattr(result, "sampled_v", True))
    action = getattr(result, "v_std", None)
    span = getattr(result, "v_std_range", None)
    override = getattr(result, "v_std_override", None)
    if not sampled:
        if action is not None:
            return f"std=off (deterministic; head={float(action):.4f})"
        return "std=off (deterministic)"
    mode = f"override={float(override):.4f}" if override is not None else "sampled"
    if action is None and span is None:
        return f"std=n/a ({mode})"
    if span is not None and abs(float(span[1]) - float(span[0])) > 1e-6:
        lo, hi = float(span[0]), float(span[1])
        if action is not None:
            return f"std={lo:.4f}..{hi:.4f}, action={float(action):.4f} ({mode})"
        return f"std={lo:.4f}..{hi:.4f} ({mode})"
    val = float(action) if action is not None else float(span[0])
    return f"std={val:.4f} ({mode})"


def _clamp_mark(point: Sequence[float]) -> list[float]:
    if len(point) != 2:
        raise ValueError(f"mark must have 2 coordinates, got {len(point)}")
    return [
        round(min(1.0, max(0.0, float(point[0]))), 6),
        round(min(1.0, max(0.0, float(point[1]))), 6),
    ]


def _new_mark_close(text: str, last_mark_end: int) -> tuple[bool, int]:
    """True only when a new ``[MARK]`` closes at the end of ``text``.

    Tracking ``last_mark_end`` prevents trailing whitespace emitted after ``]``
    from re-triggering the same ``[MARK]``.
    """
    from agent.modes import S2_MARK_TOKEN

    stripped = text.rstrip()
    if stripped.endswith(S2_MARK_TOKEN) and len(stripped) > last_mark_end:
        return True, len(stripped)
    return False, last_mark_end


def _resolve_move_v(
    active_mark: list[float] | None, token_v: list[float],
) -> list[float]:
    """Use the active ``[MARK]`` point when one is set, else ``token_v``."""
    return list(active_mark) if active_mark is not None else list(token_v)


def _replace_image(prompt: str | list[dict], image: Image.Image) -> list[dict]:
    """Copy ``prompt`` and replace its last image slot in-place with ``image``.

    Unlike :func:`_messages`, this overwrites an existing image part (whether
    keyed by ``"path"`` or ``"image"``) so mid-message ``[MARK]`` keeps a
    single image slot. Falls back to :func:`_messages` when no image part
    exists yet.
    """
    if isinstance(prompt, str):
        return _messages(prompt, image)
    if not isinstance(prompt, list) or not prompt:
        raise TypeError(
            "prompt must be a string or a non-empty list of chat messages, "
            f"got {type(prompt).__name__}"
        )
    messages = copy.deepcopy(prompt)
    image_part = {"type": "image", "image": image}
    for msg in reversed(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for idx in range(len(content) - 1, -1, -1):
            part = content[idx]
            if isinstance(part, dict) and part.get("type") == "image":
                content[idx] = image_part
                return messages
    return _messages(messages, image)


def _extend_encoded_with_reply(
    encoded: dict[str, Any], generated_ids: list[int],
) -> dict[str, Any]:
    """Append ``generated_ids`` to a single-row encoded prompt for re-prefill."""
    if not generated_ids:
        return dict(encoded)
    ids = encoded["input_ids"]
    if int(ids.shape[0]) != 1:
        raise ValueError(
            f"_extend_encoded_with_reply expects batch 1, got {tuple(ids.shape)}"
        )
    out = dict(encoded)
    gen = torch.tensor([generated_ids], dtype=ids.dtype, device=ids.device)
    out["input_ids"] = torch.cat((ids, gen), dim=1)
    n_gen = len(generated_ids)
    mask = encoded["attention_mask"]
    out["attention_mask"] = torch.cat(
        (mask, torch.ones((1, n_gen), dtype=mask.dtype, device=mask.device)),
        dim=1,
    )
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in encoded and encoded[key] is not None:
            t = encoded[key]
            out[key] = torch.cat(
                (t, torch.zeros((1, n_gen), dtype=t.dtype, device=t.device)),
                dim=1,
            )
    return out


def _combined_continuation_codes(
    prompt_plan: tuple[list[int], list[list[float]]] | None,
    prompt_len: int,
    prefill_read: list[float],
    tokens_so_far: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Prompt replay codes plus reply-token ``prev_coords`` for re-prefill."""
    positions: list[int] = []
    coords: list[list[float]] = []
    if prompt_plan is not None:
        for pos, row in zip(*prompt_plan):
            if int(pos) < prompt_len:
                positions.append(int(pos))
                coords.append([float(v) for v in row])
    for idx in range(len(tokens_so_far)):
        positions.append(prompt_len + idx)
        if idx == 0:
            coords.append([float(v) for v in prefill_read])
        else:
            prev = tokens_so_far[idx - 1]
            coords.append([
                float(prev["s"][0]),
                float(prev["s"][1]),
                float(prev["v"][0]),
                float(prev["v"][1]),
            ])
    if not positions:
        return None
    return (
        torch.tensor([coords], dtype=torch.float32, device=device),
        torch.tensor([positions], dtype=torch.long, device=device),
    )


def _frame_to_image(
    base_frame: np.ndarray, mark: list[float] | None, gold_r: float,
) -> Image.Image:
    frame = draw_mark(base_frame, mark, gold_r) if mark is not None else base_frame
    return Image.fromarray(frame, mode="RGB")


def _messages(prompt: str | list[dict], image: Image.Image) -> list[dict]:
    """Prompt text first, frozen frame last.

    A string becomes one user turn. A message list is copied and the
    image is appended to its last turn. No words are added.
    """
    image_part = {"type": "image", "image": image}
    if isinstance(prompt, str):
        return [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}, image_part],
        }]
    if not isinstance(prompt, list) or not prompt:
        raise TypeError(
            "prompt must be a string or a non-empty list of chat messages, "
            f"got {type(prompt).__name__}"
        )
    messages = copy.deepcopy(prompt)
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content}, image_part]
    elif isinstance(content, list):
        if not any(
            isinstance(part, dict) and part.get("type") == "image"
            for part in content
        ):
            content.append(image_part)
    else:
        raise TypeError(
            "the last message content must be a string or a list of parts, "
            f"got {type(content).__name__}"
        )
    return messages


def _frozen_image(game: discreteGame) -> Image.Image:
    return Image.fromarray(canonical_frame(game), mode="RGB")


def _eos_ids(vl) -> set[int]:
    eos = getattr(vl.model.generation_config, "eos_token_id", None)
    if eos is None:
        tokenizer = getattr(vl.processor, "tokenizer", vl.processor)
        eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        raise RuntimeError(
            "Gemma has no eos_token_id on the generation config or the tokenizer"
        )
    if isinstance(eos, int):
        return {eos}
    return {int(item) for item in eos}


def _sample(logits: torch.Tensor, sampling: dict) -> torch.Tensor:
    if not sampling.get("do_sample", True):
        return torch.argmax(logits, dim=-1)
    chosen = [
        _sample_row(logits[row], sampling) for row in range(logits.shape[0])
    ]
    return torch.tensor(chosen, dtype=torch.long, device=logits.device)


def _sample_row(logits: torch.Tensor, sampling: dict) -> int:
    scores = logits.float()
    temperature = sampling.get("temperature", None)
    if temperature is not None and float(temperature) != 1.0:
        scores = scores / float(temperature)
    top_k = sampling.get("top_k")
    if top_k:
        k = min(int(top_k), int(scores.shape[-1]))
        cutoff = torch.topk(scores, k).values[-1]
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    top_p = sampling.get("top_p")
    if top_p is not None and float(top_p) < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True)
        cumulative = sorted_scores.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_idx, sorted_scores)
    probs = scores.softmax(dim=-1)
    if not torch.isfinite(probs).all():
        raise RuntimeError("token sampling produced non-finite probabilities")
    return int(torch.multinomial(probs, 1))

