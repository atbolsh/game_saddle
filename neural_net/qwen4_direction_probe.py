"""Dedicated one-step sense-of-direction probe for ``Qwen/Qwen4-35B-A3B``.

Follows Qwen4's official HuggingFace Transformers contract:

* Loads ``Qwen/Qwen4-35B-A3B`` (BF16) with ``AutoModelForMultimodalLM`` and
  ``device_map="auto"`` (so on a 96 GB GPU box the ~113 GB checkpoint spills
  cleanly to CPU RAM rather than OOMing).
* Loads Qwen4's official reference Python processor/tokenizer via
  ``AutoProcessor.from_pretrained(..., trust_remote_code=True)`` (requires
  ``tiktoken`` and ``transformers >= 5.26.0``).
* Controls thinking natively via ``reasoning_effort``
  (``"high"``, ``"xhigh"``, ``"low"``, ``"off"``) and ``preserve_thinking=True``.
* Uses Qwen4's official per-mode sampling parameters (thinking: temp 1.0,
  top_p 0.95, top_k 20; non-thinking: temp 0.7, top_p 0.80, top_k 20).
* Parses thinking vs. final answer strictly in token space using Qwen4's
  control token IDs (``248068`` / ``248069`` / ``248046``), never stripping
  them with ``skip_special_tokens=True`` into one undifferentiated blob and
  never attaching ungated stop regexes that cut off mid-thought.

Completely standalone from Gemma S2 / NAMS / Localizer / S1. Uses the
isolated prompt in :mod:`agent.qwen_prompts`.
"""

from __future__ import annotations

import gc
import logging
import time
from collections import Counter
from typing import Any, Callable, Sequence

from PIL import Image

from agent import run_logging
from agent.config import CONFIG
from agent.game_io import new_multi_gold_game
from agent.qwen_prompts import build_qwen4_direction_messages
from neural_net.render import canonical_frame

logger = logging.getLogger(__name__)

QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
MIN_TRANSFORMERS_QWEN4 = "5.26.0"
_INSTALL_HINT = f"pip install -U 'transformers>={MIN_TRANSFORMERS_QWEN4},<5.27' tiktoken xgrammar"

QWEN4_REASONING_EFFORTS: tuple[str, ...] = ("high", "xhigh", "low", "off")
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_MAX_NEW_TOKENS = 4096

# Official Qwen4 special control token IDs (tokenizer_config.json / encoding_qwen4.py).
QWEN4_EOS_ID = 248044
QWEN4_IM_END_ID = 248046
QWEN4_THINK_START_ID = 248068
QWEN4_THINK_END_ID = 248069


def qwen4_sampling_kwargs(
    reasoning_effort: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Official Qwen4-35B-A3B sampling parameters per thinking mode."""
    if reasoning_effort not in QWEN4_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {QWEN4_REASONING_EFFORTS}, "
            f"got {reasoning_effort!r}"
        )
    limit = int(max_new_tokens)
    if limit < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens!r}")
    if reasoning_effort == "off":
        return {
            "max_new_tokens": limit,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "repetition_penalty": 1.0,
        }
    return {
        "max_new_tokens": limit,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
    }


def split_qwen4_response(
    generated_ids: Sequence[int],
    decode_fn: Callable[[list[int]], str],
    *,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    prompt_ended_with_think: bool = True,
    think_start_id: int = QWEN4_THINK_START_ID,
    think_end_id: int = QWEN4_THINK_END_ID,
    stop_ids: Sequence[int] = (QWEN4_IM_END_ID, QWEN4_EOS_ID),
) -> dict[str, Any]:
    """Split generated token IDs into ``thinking`` and ``answer`` in token space.

    When ``reasoning_effort != "off"``, Qwen4's ``add_generation_prompt=True``
    appends ``THINK_O`` (248068) to the end of the prompt, so generated tokens
    start inside the thinking block and emit ``THINK_C`` (248069) before the
    final answer (or immediately at index 0 if the model skips thinking).
    If ``THINK_C`` is never emitted before truncation, ``truncated_thinking``
    is set to True rather than silently reporting reasoning as the final answer.
    """
    if reasoning_effort not in QWEN4_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {QWEN4_REASONING_EFFORTS}, "
            f"got {reasoning_effort!r}"
        )
    ids = [int(t) for t in generated_ids]
    stop_set = {int(s) for s in stop_ids}
    cut = len(ids)
    for idx, tid in enumerate(ids):
        if tid in stop_set:
            cut = idx
            break
    body = ids[:cut]

    thinking_ids: list[int] = []
    answer_ids: list[int] = []
    truncated_thinking = False

    if reasoning_effort == "off":
        # Strip any accidental leading think control tokens while keeping text intact.
        pos = 0
        while pos < len(body) and body[pos] in (int(think_start_id), int(think_end_id)):
            pos += 1
        answer_ids = body[pos:]
    else:
        if body and body[0] == int(think_start_id):
            start_idx = 1
            in_think = True
        else:
            start_idx = 0
            in_think = bool(prompt_ended_with_think)

        if in_think:
            close_pos: int | None = None
            for idx in range(start_idx, len(body)):
                if body[idx] == int(think_end_id):
                    close_pos = idx
                    break
            if close_pos is not None:
                thinking_ids = body[start_idx:close_pos]
                answer_ids = body[close_pos + 1:]
            else:
                thinking_ids = body[start_idx:]
                answer_ids = []
                truncated_thinking = True
        else:
            answer_ids = body

    thinking = decode_fn(thinking_ids).strip() if thinking_ids else ""
    answer = decode_fn(answer_ids).strip() if answer_ids else ""
    return {
        "thinking": thinking,
        "answer": answer,
        "n_thinking_tokens": len(thinking_ids),
        "n_answer_tokens": len(answer_ids),
        "n_new_tokens": len(ids),
        "truncated_thinking": truncated_thinking,
    }


def _check_qwen4_deps() -> str:
    import transformers
    from packaging.version import Version

    installed = transformers.__version__
    if Version(installed) < Version(MIN_TRANSFORMERS_QWEN4):
        raise RuntimeError(
            f"{QWEN4_MODEL_ID} requires transformers >= {MIN_TRANSFORMERS_QWEN4}, "
            f"but {installed} is installed. Run: {_INSTALL_HINT}"
        )
    missing: list[str] = []
    for mod in ("tiktoken", "xgrammar"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"{QWEN4_MODEL_ID}'s reference processor/tokenizer requires "
            f"{', '.join(missing)}. Run: {_INSTALL_HINT}"
        )
    return installed


def _input_device(model: Any) -> Any:
    emb = model.get_input_embeddings()
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    return next(model.parameters()).device


def _device_summary(model: Any) -> str:
    dmap = getattr(model, "hf_device_map", None)
    if not isinstance(dmap, dict) or not dmap:
        return str(_input_device(model))
    counts = Counter(str(v) for v in dmap.values())
    parts = [f"{dev}={n}" for dev, n in sorted(counts.items())]
    return ", ".join(parts)


class Qwen4DirectionProbe:
    """One loaded ``Qwen/Qwen4-35B-A3B`` (BF16) model and one board.

    One question ends the board; the next question requires :meth:`new_game`.
    """

    def __init__(self, model_id: str = QWEN4_MODEL_ID) -> None:
        self.model_id = str(model_id)
        self.model: Any = None
        self.processor: Any = None
        self.game: Any = None
        self.used = False
        self._loaded = False

    def load(self) -> dict[str, Any]:
        """Load ``Qwen/Qwen4-35B-A3B`` BF16 with ``device_map='auto'``."""
        if self._loaded and self.model is not None and self.processor is not None:
            return {
                "model_id": self.model_id,
                "devices": _device_summary(self.model),
            }
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        tf_ver = _check_qwen4_deps()
        self.unload()
        token = CONFIG.hf_token or None
        logger.info(
            "Loading %s (BF16, device_map='auto', trust_remote_code=True processor, transformers %s)",
            self.model_id, tf_ver,
        )
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                token=token,
            )
            self.model = AutoModelForMultimodalLM.from_pretrained(
                self.model_id,
                device_map="auto",
                dtype="auto",
                token=token,
            )
        except Exception:
            self.unload()
            raise
        self.model.eval()
        self._loaded = True
        devices = _device_summary(self.model)
        gpu_gib = (
            round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        logger.info("%s loaded (%s, gpu_alloc=%.2f GiB).", self.model_id, devices, gpu_gib)
        return {
            "model_id": self.model_id,
            "transformers": tf_ver,
            "devices": devices,
            "gpu_allocated_gib": gpu_gib,
        }

    def unload(self) -> None:
        import torch

        self.model = None
        self.processor = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def new_game(
        self,
        n_gold: int | None,
        opening: str,
        *,
        num_extra_walls: int = 0,
    ) -> dict[str, Any]:
        """Deal a fresh board. Opens the one-question slot."""
        if not self._loaded or self.model is None:
            raise RuntimeError("Load Qwen4-35B-A3B first.")
        self.game = new_multi_gold_game(
            gameSize=CONFIG.game_size,
            n_gold=n_gold,
            opening=opening,
            num_extra_walls=int(num_extra_walls),
        )
        self.used = False
        return {
            "n_gold": len(self.game.settings.gold),
            "opening": opening,
            "n_walls": len(self.game.settings.walls),
            "frame": canonical_frame(self.game),
        }

    def ask(
        self,
        question: str,
        *,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> dict[str, Any]:
        """Ask one question about the current board. Raises on a second call."""
        import torch

        text = str(question).strip()
        if not text:
            raise RuntimeError("The question is empty.")
        if not self._loaded or self.model is None or self.processor is None:
            raise RuntimeError("Load Qwen4-35B-A3B first.")
        if self.game is None:
            raise RuntimeError("Start a game first.")
        if self.used:
            raise RuntimeError(
                "This game already had its one step. Start a new game."
            )

        gen_kwargs = qwen4_sampling_kwargs(reasoning_effort, max_new_tokens)
        frame = canonical_frame(self.game)
        pil_image = Image.fromarray(frame, mode="RGB")
        messages = build_qwen4_direction_messages(pil_image, text)

        encoded = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            reasoning_effort=reasoning_effort,
            preserve_thinking=True,
        )
        target_dev = _input_device(self.model)
        inputs: dict[str, Any] = {}
        for key, value in encoded.items():
            inputs[key] = value.to(target_dev) if isinstance(value, torch.Tensor) else value

        n_prompt = int(inputs["input_ids"].shape[1])
        prompt_ended_with_think = int(inputs["input_ids"][0, -1].item()) == QWEN4_THINK_START_ID
        tokenizer = getattr(self.processor, "tokenizer", self.processor)

        started = time.perf_counter()
        parsed: dict[str, Any] | None = None
        err: str | None = None
        try:
            with torch.inference_mode():
                out = self.model.generate(**inputs, **gen_kwargs)
            new_ids = [int(t) for t in out[0][n_prompt:].detach().cpu().tolist()]
            parsed = split_qwen4_response(
                new_ids,
                lambda seq: tokenizer.decode(seq, skip_special_tokens=False),
                reasoning_effort=reasoning_effort,
                prompt_ended_with_think=prompt_ended_with_think,
            )
            elapsed = round(time.perf_counter() - started, 2)
            result = {
                **parsed,
                "n_prompt_tokens": n_prompt,
                "seconds": elapsed,
                "reasoning_effort": reasoning_effort,
                "max_new_tokens": int(max_new_tokens),
            }
            self.used = True
            return result
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            run_logging.log_llm_call(
                model=f"qwen4-35b-a3b ({self.model_id})",
                kind="qwen4_direction",
                request={"question": text, "n_prompt_tokens": n_prompt},
                params={**gen_kwargs, "reasoning_effort": reasoning_effort},
                response=parsed,
                error=err,
            )
