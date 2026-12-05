"""Fast one-step sense-of-direction probe for ``Qwen/Qwen4-35B-A3B``.

Supports three backends, all using the same isolated prompt
(:mod:`agent.qwen_prompts`), official Qwen4 ``reasoning_effort`` controls,
official per-mode sampling parameters, and live token streaming:

* ``transformers-fp8`` (default): ``Qwen/Qwen4-35B-A3B-FP8`` (~56 GiB total,
  fits 100% inside a 96 GB GPU with ``device_map={"": 0}``), loaded with
  ``experts_implementation="grouped_mm"`` (auto-switches to fused Triton FP8
  ``batched_mm`` during decode, eliminating the 256-expert eager Python loop)
  and ``use_kernels=True`` (compiled CUDA ``fla`` Gated DeltaNet +
  ``causal_conv1d`` Hub kernels via the ``kernels`` package).
* ``transformers-bf16``: ``Qwen/Qwen4-35B-A3B`` (~113 GiB BF16,
  ``device_map="auto"`` keeping the 40 decoder layers on GPU while Transformers
  keeps the 41 GiB PLE table off GPU), also with ``grouped_mm`` +
  ``use_kernels=True``.
* ``openai-server``: connects to a local OpenAI-compatible server
  (``llama-server``, ``vLLM``, or ``SGLang`` with MTP speculative decoding,
  100–300+ tok/s) and streams ``reasoning_content`` + ``content`` live.

Completely standalone from Gemma S2 / NAMS / Localizer / S1.
"""

from __future__ import annotations

import base64
import gc
import io
import logging
import queue
import threading
import time
from collections import Counter
from typing import Any, Callable, Sequence

from PIL import Image

from agent import run_logging
from agent.config import CONFIG
from agent.game_io import new_multi_gold_game
from agent.qwen_prompts import QWEN4_DIRECTION_SYSTEM_PROMPT, build_qwen4_direction_messages
from neural_net.render import canonical_frame

logger = logging.getLogger(__name__)

QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_FP8_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
MIN_TRANSFORMERS_QWEN4 = "5.26.0"
_INSTALL_HINT = (
    f"pip install -U 'transformers>={MIN_TRANSFORMERS_QWEN4},<5.27' "
    "tiktoken xgrammar kernels"
)

QWEN4_BACKENDS: tuple[tuple[str, str], ...] = (
    ("Transformers: Qwen4-35B-A3B-FP8 (~56 GB GPU, grouped_mm + kernels)", "transformers-fp8"),
    ("Transformers: Qwen4-35B-A3B BF16 (~113 GB, grouped_mm + kernels)", "transformers-bf16"),
    ("Local server (llama-server / vLLM / SGLang, fastest)", "openai-server"),
)
DEFAULT_BACKEND = "transformers-fp8"
DEFAULT_SERVER_URL = "http://127.0.0.1:8081/v1"

QWEN4_REASONING_EFFORTS: tuple[str, ...] = ("high", "xhigh", "low", "off")
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_MAX_NEW_TOKENS = 4096

# Official Qwen4 special control token IDs (tokenizer_config.json / encoding_qwen4.py).
QWEN4_EOS_ID = 248044
QWEN4_IM_END_ID = 248046
QWEN4_THINK_START_ID = 248068
QWEN4_THINK_END_ID = 248069

UpdateCallback = Callable[[dict[str, Any]], None]


def qwen4_sampling_kwargs(
    reasoning_effort: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Official Qwen4-35B-A3B sampling parameters per thinking mode (HF generate)."""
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
    """Split generated token IDs into ``thinking`` and ``answer`` in token space."""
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
            f"{QWEN4_FP8_MODEL_ID} requires transformers >= {MIN_TRANSFORMERS_QWEN4}, "
            f"but {installed} is installed. Run: {_INSTALL_HINT}"
        )
    missing: list[str] = []
    for mod in ("tiktoken", "xgrammar", "kernels"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"Fast Qwen4 Transformers inference requires {', '.join(missing)}. "
            f"Run: {_INSTALL_HINT}"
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


def _choose_device_map(backend: str) -> Any:
    """Keep FP8 100% on GPU 0 when VRAM >= 68 GiB (avoids transformers#51714
    CPU-offload crash and keeps all 40 layers + PLE resident on GPU)."""
    import torch

    if backend == "transformers-fp8" and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if total_gib >= 68.0:
            return {"": 0}
    return "auto"


def _make_token_streamer() -> Any:
    """Raw token-ID streamer (skips prompt batch, pushes each generated token ID)."""
    from transformers.generation.streamers import BaseStreamer

    class _TokenIdStreamer(BaseStreamer):
        def __init__(self) -> None:
            self.queue: queue.Queue[int | None] = queue.Queue()
            self._saw_prompt = False

        def put(self, value: Any) -> None:
            if not self._saw_prompt:
                self._saw_prompt = True
                return
            flat = value.detach().cpu().reshape(-1).tolist()
            for tid in flat:
                self.queue.put(int(tid))

        def end(self) -> None:
            self.queue.put(None)

    return _TokenIdStreamer()


def _pil_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class Qwen4DirectionProbe:
    """One loaded Qwen4-35B-A3B backend (Transformers FP8/BF16 or local server)
    and one board. One question ends the board; next requires :meth:`new_game`.
    """

    def __init__(self, model_id: str = QWEN4_FP8_MODEL_ID) -> None:
        self.model_id = str(model_id)
        self.backend = DEFAULT_BACKEND
        self.server_url = DEFAULT_SERVER_URL
        self.model: Any = None
        self.processor: Any = None
        self.client: Any = None
        self.server_model: str = ""
        self.game: Any = None
        self.used = False
        self._loaded = False

    def load(
        self,
        *,
        backend: str = DEFAULT_BACKEND,
        server_url: str = DEFAULT_SERVER_URL,
    ) -> dict[str, Any]:
        """Load the selected Qwen4 backend."""
        valid = {code for _label, code in QWEN4_BACKENDS}
        if backend not in valid:
            raise ValueError(f"unknown backend {backend!r}; expected one of {sorted(valid)}")
        self.unload()
        self.backend = backend
        self.server_url = str(server_url).strip() or DEFAULT_SERVER_URL

        if backend == "openai-server":
            return self._load_server(self.server_url)
        return self._load_transformers(backend)

    def _load_server(self, base_url: str) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key="EMPTY")
        try:
            listed = client.models.list()
            model_ids = [m.id for m in (listed.data or [])]
        except Exception as exc:
            raise RuntimeError(
                f"Could not reach local Qwen4 server at {base_url}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not model_ids:
            raise RuntimeError(f"Server at {base_url} reported no loaded models")
        self.client = client
        self.server_model = model_ids[0]
        self.model_id = self.server_model
        self._loaded = True
        logger.info("Connected to local server %s (model=%s).", base_url, self.server_model)
        return {
            "backend": "openai-server",
            "model_id": self.server_model,
            "devices": f"server @ {base_url}",
            "experts": "server-native",
            "use_kernels": True,
            "gpu_allocated_gib": 0.0,
        }

    def _load_transformers(self, backend: str) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        tf_ver = _check_qwen4_deps()
        self.model_id = (
            QWEN4_FP8_MODEL_ID if backend == "transformers-fp8" else QWEN4_MODEL_ID
        )
        token = CONFIG.hf_token or None
        dev_map = _choose_device_map(backend)
        logger.info(
            "Loading %s (backend=%s, device_map=%r, experts_implementation='grouped_mm', "
            "use_kernels=True, transformers %s)",
            self.model_id, backend, dev_map, tf_ver,
        )
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                token=token,
            )
            self.model = AutoModelForMultimodalLM.from_pretrained(
                self.model_id,
                device_map=dev_map,
                dtype="auto",
                experts_implementation="grouped_mm",
                use_kernels=True,
                token=token,
            )
        except Exception:
            self.unload()
            raise
        self.model.eval()
        self._loaded = True
        devices = _device_summary(self.model)
        experts = (
            self.model.get_experts_implementation()
            if hasattr(self.model, "get_experts_implementation")
            else "grouped_mm"
        )
        gpu_gib = (
            round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        logger.info(
            "%s loaded (devices=%s, experts=%s, gpu_alloc=%.2f GiB).",
            self.model_id, devices, experts, gpu_gib,
        )
        return {
            "backend": backend,
            "model_id": self.model_id,
            "transformers": tf_ver,
            "devices": devices,
            "experts": str(experts),
            "use_kernels": True,
            "gpu_allocated_gib": gpu_gib,
        }

    def unload(self) -> None:
        import torch

        self.model = None
        self.processor = None
        self.client = None
        self.server_model = ""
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
        if not self._loaded:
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
        on_update: UpdateCallback | None = None,
    ) -> dict[str, Any]:
        """Ask one question about the current board with live streaming updates."""
        text = str(question).strip()
        if not text:
            raise RuntimeError("The question is empty.")
        if not self._loaded:
            raise RuntimeError("Load Qwen4-35B-A3B first.")
        if self.game is None:
            raise RuntimeError("Start a game first.")
        if self.used:
            raise RuntimeError(
                "This game already had its one step. Start a new game."
            )

        frame = canonical_frame(self.game)
        pil_image = Image.fromarray(frame, mode="RGB")
        if self.backend == "openai-server":
            result = self._ask_server(
                pil_image, text, reasoning_effort, max_new_tokens, on_update,
            )
        else:
            result = self._ask_transformers(
                pil_image, text, reasoning_effort, max_new_tokens, on_update,
            )
        self.used = True
        return result

    def _ask_server(
        self,
        pil_image: Image.Image,
        text: str,
        reasoning_effort: str,
        max_new_tokens: int,
        on_update: UpdateCallback | None,
    ) -> dict[str, Any]:
        assert self.client is not None
        params = qwen4_sampling_kwargs(reasoning_effort, max_new_tokens)
        data_url = _pil_to_data_url(pil_image)
        messages = [
            {"role": "system", "content": QWEN4_DIRECTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": text},
                ],
            },
        ]
        extra_body: dict[str, Any] = {
            "top_k": params["top_k"],
            "min_p": 0.0,
            "chat_template_kwargs": {
                "reasoning_effort": reasoning_effort,
                "enable_thinking": reasoning_effort != "off",
                "preserve_thinking": True,
            },
        }
        presence = 1.5 if reasoning_effort == "off" else 0.0
        started = time.perf_counter()
        thinking_parts: list[str] = []
        answer_parts: list[str] = []
        n_prompt = 0
        n_completion = 0
        finish_reason: str | None = None
        last_push = 0.0
        err: str | None = None
        result: dict[str, Any] | None = None
        try:
            stream = self.client.chat.completions.create(
                model=self.server_model,
                messages=messages,
                max_tokens=int(max_new_tokens),
                temperature=params["temperature"],
                top_p=params["top_p"],
                presence_penalty=presence,
                stream=True,
                stream_options={"include_usage": True},
                extra_body=extra_body,
            )
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    n_prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                    n_completion = int(getattr(usage, "completion_tokens", 0) or 0)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = str(choice.finish_reason)
                delta = choice.delta
                r_piece = (
                    getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", None)
                    or ""
                )
                c_piece = getattr(delta, "content", None) or ""
                if r_piece:
                    thinking_parts.append(str(r_piece))
                if c_piece:
                    answer_parts.append(str(c_piece))
                now = time.perf_counter()
                if on_update is not None and (now - last_push >= 0.15):
                    last_push = now
                    elapsed = max(1e-3, now - started)
                    on_update({
                        "thinking": "".join(thinking_parts).strip(),
                        "answer": "".join(answer_parts).strip(),
                        "n_new_tokens": n_completion or (len(thinking_parts) + len(answer_parts)),
                        "seconds": round(elapsed, 2),
                        "tok_per_s": round(
                            (n_completion or (len(thinking_parts) + len(answer_parts))) / elapsed,
                            1,
                        ),
                    })
            elapsed = max(1e-3, time.perf_counter() - started)
            thinking = "".join(thinking_parts).strip()
            answer = "".join(answer_parts).strip()
            truncated = bool(
                reasoning_effort != "off" and finish_reason == "length" and not answer
            )
            n_new = n_completion or (len(thinking_parts) + len(answer_parts))
            result = {
                "thinking": thinking,
                "answer": answer,
                "n_prompt_tokens": n_prompt,
                "n_thinking_tokens": len(thinking_parts),
                "n_answer_tokens": len(answer_parts),
                "n_new_tokens": n_new,
                "truncated_thinking": truncated,
                "seconds": round(elapsed, 2),
                "tok_per_s": round(n_new / elapsed, 1),
                "reasoning_effort": reasoning_effort,
                "max_new_tokens": int(max_new_tokens),
            }
            return result
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            run_logging.log_llm_call(
                model=f"qwen4-server ({self.server_model})",
                kind="qwen4_direction",
                request={"question": text, "n_prompt_tokens": n_prompt},
                params={**params, "reasoning_effort": reasoning_effort, "presence_penalty": presence},
                response=result,
                error=err,
            )

    def _ask_transformers(
        self,
        pil_image: Image.Image,
        text: str,
        reasoning_effort: str,
        max_new_tokens: int,
        on_update: UpdateCallback | None,
    ) -> dict[str, Any]:
        import torch

        assert self.model is not None and self.processor is not None
        gen_kwargs = qwen4_sampling_kwargs(reasoning_effort, max_new_tokens)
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
        decode_fn = lambda seq: tokenizer.decode(seq, skip_special_tokens=False)

        streamer = _make_token_streamer()
        worker_err: list[BaseException] = []

        def _run_gen() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**inputs, streamer=streamer, **gen_kwargs)
            except BaseException as exc:
                worker_err.append(exc)
                streamer.end()

        started = time.perf_counter()
        first_tok_t: float | None = None
        collected: list[int] = []
        last_push = 0.0
        parsed: dict[str, Any] | None = None
        err: str | None = None

        thread = threading.Thread(target=_run_gen, name="qwen4-generate", daemon=True)
        thread.start()
        try:
            while True:
                item = streamer.queue.get()
                if item is None:
                    break
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                collected.append(item)
                now = time.perf_counter()
                if on_update is not None and (now - last_push >= 0.15):
                    last_push = now
                    live = split_qwen4_response(
                        collected,
                        decode_fn,
                        reasoning_effort=reasoning_effort,
                        prompt_ended_with_think=prompt_ended_with_think,
                    )
                    decode_s = max(1e-3, now - (first_tok_t or started))
                    on_update({
                        **live,
                        "seconds": round(now - started, 2),
                        "tok_per_s": round(len(collected) / decode_s, 1),
                    })
            thread.join()
            if worker_err:
                raise worker_err[0]
            elapsed = max(1e-3, time.perf_counter() - started)
            decode_s = max(1e-3, time.perf_counter() - (first_tok_t or started))
            parsed = split_qwen4_response(
                collected,
                decode_fn,
                reasoning_effort=reasoning_effort,
                prompt_ended_with_think=prompt_ended_with_think,
            )
            return {
                **parsed,
                "n_prompt_tokens": n_prompt,
                "seconds": round(elapsed, 2),
                "ttft_seconds": round((first_tok_t - started) if first_tok_t else elapsed, 2),
                "tok_per_s": round(len(collected) / decode_s, 1),
                "reasoning_effort": reasoning_effort,
                "max_new_tokens": int(max_new_tokens),
            }
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            run_logging.log_llm_call(
                model=f"{self.backend} ({self.model_id})",
                kind="qwen4_direction",
                request={"question": text, "n_prompt_tokens": n_prompt},
                params={**gen_kwargs, "reasoning_effort": reasoning_effort},
                response=parsed,
                error=err,
            )
