"""Gemma 4 with a Localizer readout on one decoder layer.

The Localizer reads the image-token states at ``KEPT_LAYER`` and the
hidden state of the token being generated, and emits
``(s_x, s_y, v_x, v_y)``. A prompt with no image
yields ``NO_IMAGE_COORD`` (0.5) for every coordinate.

``CoordEmbedder`` is installed on the token embedding and stays
disabled. It does nothing until a later phase sets ``enabled``.

Save / load slices:

* save_all / load_all — Gemma slice plus localizer.pt and coord_embed.pt
* save_gemma / load_gemma — Gemma only
* save_snapshot / load_snapshot — the Localizer bundle
* load_parts — a Gemma directory and a Localizer directory, separately
* load_coord_checkpoint — a PEFT adapter plus coord_embed.pt, no Localizer file
* S1S2.save / S1S2.load — a save_all directory plus s1.pt (weights/full/)

A readout file without ``coord_order`` (and a coord file without
``codes: ["s", "v"]``) is a 3-point checkpoint. Loaders raise and name
``python -m neural_net.convert_to_sv``.

A PEFT adapter (the aug27 checkpoints) is saved with save_pretrained.
A bare HuggingFace Gemma is saved as a full state_dict; that file is
the whole 12B and is large on purpose.

A sep24 snapshot that only has ``coord_head.pt`` is rejected by name.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agent.model import VLModel, spec_for
from neural_net.coord_embed import CoordEmbedder
from neural_net.localizer import (
    COORD_ORDER,
    DEFAULT_V_STD,
    KEPT_LAYER,
    LayerTap,
    Localizer,
    gather_grid,
    grid_positions,
    no_image_coords,
    no_image_v_std,
    sample_v as sample_v_coords,
)

logger = logging.getLogger(__name__)


def _wants_cache_position(model: nn.Module) -> bool:
    """Current transformers places a cached step with cache_position.
    Pass it when the forward signature names it or accepts **kwargs."""
    import inspect

    params = inspect.signature(model.forward).parameters
    if "cache_position" in params:
        return True
    return any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
    )


def _hidden_size(model: nn.Module) -> int:
    cfg = model.config
    for obj in (cfg, getattr(cfg, "text_config", None)):
        size = getattr(obj, "hidden_size", None) if obj is not None else None
        if size:
            return int(size)
    raise RuntimeError(
        "Gemma config has no hidden_size (checked config and text_config)"
    )


def _find_lm_head(model: nn.Module) -> nn.Module:
    found: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()
    for name, module in model.named_modules():
        if name.split(".")[-1] != "lm_head" or id(module) in seen:
            continue
        seen.add(id(module))
        found.append((name, module))
    if len(found) != 1:
        names = [name for name, _ in found]
        raise RuntimeError(
            f"expected exactly one lm_head, found {len(found)}: {names}"
        )
    return found[0][1]


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _cached_forward(model: nn.Module, inputs: dict[str, Any]) -> tuple[torch.Tensor, Any]:
    """One cached Gemma forward. Logits are the last position, ``[B, V]``.

    Runs under ``inference_mode``. ``S1S2.generate`` and the weekend
    eval both go through this, so a training step must not: the LoRA
    graph is the coord-tf suffix forward, not this function.
    """
    pos = inputs.get("position_ids")
    if pos is not None and _wants_cache_position(model):
        inputs = dict(inputs)
        inputs["cache_position"] = pos[0]
    with torch.inference_mode():
        out = model(**inputs, use_cache=True, logits_to_keep=1)
    logits = out.logits
    if logits.dim() == 3:
        logits = logits[:, -1, :]
    elif logits.dim() != 2:
        raise RuntimeError(f"logits rank {logits.dim()}, expected 2 or 3")
    past = getattr(out, "past_key_values", None)
    if past is None:
        raise RuntimeError("Gemma forward returned no past_key_values")
    return logits, past


def _readout_coords(
    localizer: Localizer,
    grid: torch.Tensor,
    query: torch.Tensor,
    *,
    sample_v: bool = True,
    std_override: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``localizer.forward_dist`` under inference_mode; sample ``v`` by default.

    Returns ``(coords [B, 4], effective_v_std [B, 1])``. When ``sample_v`` is
    True and ``std_override`` is set, ``effective_v_std`` carries that override
    so downstream user-only logging reports the exact std used.
    """
    with torch.inference_mode():
        coords_mean, _cell_logits, v_std_full = localizer.forward_dist(grid, query)
        coords = coords_mean[:, 0, :]
        v_std = v_std_full[:, 0, :]
        if sample_v:
            coords, _log_prob = sample_v_coords(
                coords,
                v_std,
                generator=generator,
                std_override=std_override,
            )
            if std_override is not None:
                v_std = torch.full_like(v_std, float(std_override))
    return coords, v_std


def _prefill_step_with_std(
    model: nn.Module,
    tap: LayerTap,
    localizer: Localizer,
    embedder: CoordEmbedder,
    inputs: dict[str, Any],
    prompt_codes: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    sample_v: bool = True,
    std_override: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor | None, torch.Tensor]:
    if embedder is None or tap is None or localizer is None:
        raise RuntimeError("prefill_step needs a model, tap, localizer, and embedder")
    inputs = dict(inputs)
    mask = inputs["attention_mask"]
    inputs["position_ids"] = (mask.long().cumsum(-1) - 1).clamp(min=0)
    if prompt_codes is None:
        logits, past = _cached_forward(model, inputs)
    else:
        coords_in, positions_in = prompt_codes
        target = inputs["input_ids"].device
        embedder.set_pending(
            coords_in.to(device=target, dtype=torch.float32),
            positions_in.to(device=target, dtype=torch.long),
        )
        try:
            logits, past = _cached_forward(model, inputs)
        finally:
            embedder.clear_pending()
    hidden = tap.take()
    batch = int(hidden.shape[0])
    device = hidden.device
    has_mask = "mm_token_type_ids" in inputs or "token_type_ids" in inputs
    mask_tensor = inputs.get("mm_token_type_ids", inputs.get("token_type_ids"))
    if not has_mask or mask_tensor is None or not bool((mask_tensor != 0).any()):
        coords = no_image_coords(batch, 1, device)[:, 0, :]
        v_std = no_image_v_std(batch, 1, device)[:, 0, :]
        return logits, coords, past, None, v_std
    positions = grid_positions(inputs)
    grid = gather_grid(hidden, positions).to(torch.bfloat16)
    # ``hidden`` was captured inside ``_cached_forward``'s inference_mode.
    # The localizer has to run there too: LayerNorm otherwise tries to
    # save that tensor for backward and raises.
    coords, v_std = _readout_coords(
        localizer,
        grid,
        hidden[:, -1:, :],
        sample_v=sample_v,
        std_override=std_override,
        generator=generator,
    )
    return logits, coords, past, grid, v_std


def prefill_step(
    model: nn.Module,
    tap: LayerTap,
    localizer: Localizer,
    embedder: CoordEmbedder,
    inputs: dict[str, Any],
    prompt_codes: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    sample_v: bool = True,
    std_override: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor | None]:
    """Cached prefill. Returns logits ``[B, V]``, coords ``[B, 4]``, past, grid.

    ``grid`` is ``[B, 256, H]`` or None when the prompt has no image.
    The caller keeps the grid and passes it to :func:`decode_step`.
    ``inputs`` are already on the model device.

    ``prompt_codes`` is ``(coords [B, P, 4], positions [B, P])``: prompt
    tokens that carry a coordinate code, as a reply token does in decode.
    Play uses it to replay the gaze stored with recalled replies
    (:mod:`neural_net.gaze_replay`). None adds nothing.

    ``sample_v`` defaults to True: ``v`` is sampled from the Localizer's
    Gaussian distribution while ``s`` stays deterministic. Pass
    ``sample_v=False`` for deterministic mean ``v``.
    """
    logits, coords, past, grid, _v_std = _prefill_step_with_std(
        model,
        tap,
        localizer,
        embedder,
        inputs,
        prompt_codes,
        sample_v=sample_v,
        std_override=std_override,
        generator=generator,
    )
    return logits, coords, past, grid


def _decode_step_with_std(
    model: nn.Module,
    tap: LayerTap,
    localizer: Localizer,
    embedder: CoordEmbedder,
    grid: torch.Tensor | None,
    token_ids: torch.Tensor,
    past: Any,
    seq_len: int,
    prev_coords: torch.Tensor | None = None,
    *,
    sample_v: bool = True,
    std_override: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
    if embedder is None or tap is None or localizer is None:
        raise RuntimeError("decode_step needs a model, tap, localizer, and embedder")
    if token_ids.dim() != 1:
        raise ValueError(
            f"decode token_ids must be [B], got {tuple(token_ids.shape)}"
        )
    device = next(model.parameters()).device
    batch = int(token_ids.shape[0])
    step_inputs = {
        "input_ids": token_ids.to(device).view(batch, 1),
        "attention_mask": torch.ones(
            batch, seq_len + 1, dtype=torch.long, device=device
        ),
        "position_ids": torch.full(
            (batch, 1), seq_len, dtype=torch.long, device=device
        ),
        "past_key_values": past,
    }
    if prev_coords is not None:
        embedder.set_pending(
            prev_coords.unsqueeze(1).to(device),
            positions=torch.zeros(batch, 1, dtype=torch.long, device=device),
        )
    try:
        logits, past_out = _cached_forward(model, step_inputs)
        hidden = tap.take()
        if grid is None:
            coords = no_image_coords(batch, 1, device)[:, 0, :]
            v_std = no_image_v_std(batch, 1, device)[:, 0, :]
        else:
            coords, v_std = _readout_coords(
                localizer,
                grid,
                hidden,
                sample_v=sample_v,
                std_override=std_override,
                generator=generator,
            )
    finally:
        embedder.clear_pending()
    return logits, coords, past_out, v_std


def decode_step(
    model: nn.Module,
    tap: LayerTap,
    localizer: Localizer,
    embedder: CoordEmbedder,
    grid: torch.Tensor | None,
    token_ids: torch.Tensor,
    past: Any,
    seq_len: int,
    prev_coords: torch.Tensor | None = None,
    *,
    sample_v: bool = True,
    std_override: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """One cached decode step. Same contract as ``GemmaS2.decode``.

    ``token_ids`` is ``[B]``. ``seq_len`` is how many real tokens are
    already in the cache. ``prev_coords`` is ``[B, 4]`` (``s``, then
    ``v``) and is injected on the token just fed. The returned coords
    are the Localizer output at that token.
    """
    logits, coords, past_out, _v_std = _decode_step_with_std(
        model,
        tap,
        localizer,
        embedder,
        grid,
        token_ids,
        past,
        seq_len,
        prev_coords,
        sample_v=sample_v,
        std_override=std_override,
        generator=generator,
    )
    return logits, coords, past_out


def write_gemma_meta(path: str | Path, spec: Any, fmt: str) -> None:
    """``gemma_meta.json`` beside a Gemma slice. ``fmt`` is peft or state_dict."""
    if fmt not in ("peft", "state_dict"):
        raise ValueError(f"gemma format must be peft or state_dict, got {fmt!r}")
    _write_json(Path(path) / "gemma_meta.json", {
        "hf_id": spec.hf_id,
        "model_key": spec.key,
        "format": fmt,
    })


def write_readout(
    path: str | Path,
    localizer: Localizer,
    coord_embed: CoordEmbedder,
    kept_layer: int,
) -> None:
    """``localizer.pt`` and ``coord_embed.pt`` in ``path``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": localizer.state_dict(),
            "kept_layer": int(kept_layer),
            "dim": localizer.dim,
            "refine_layers": localizer.refine_layers,
            "heads": localizer.heads,
            "mlp_dim": localizer.mlp_dim,
            "v_std_hidden_dim": localizer.v_std_hidden_dim,
            "v_std_init": DEFAULT_V_STD,
            "hidden_size": localizer.hidden_size,
            "coord_order": list(COORD_ORDER),
        },
        path / "localizer.pt",
    )
    coord_embed.save(path / "coord_embed.pt")


def load_localizer_state(
    localizer: Localizer,
    state_dict: dict[str, Any],
    *,
    path: str,
) -> None:
    """Load ``state_dict`` into ``localizer``, allowing legacy pre-std checkpoints.

    Strict except when the *only* missing keys are the full ``v_std_head.*``
    group from a pre-distribution ``localizer.pt``, in which case a WARNING is
    logged and the head keeps its ``DEFAULT_V_STD`` initialization. Any
    unexpected key or any other missing key raises.
    """
    std_keys = {
        key for key in localizer.state_dict() if key.startswith("v_std_head.")
    }
    result = localizer.load_state_dict(state_dict, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            f"{path} has unexpected localizer keys: "
            f"{sorted(result.unexpected_keys)}"
        )
    missing = set(result.missing_keys)
    if not missing:
        return
    if missing == std_keys:
        logger.warning(
            "legacy localizer %s has no v_std_head; keeping default std=%.4f",
            path, DEFAULT_V_STD,
        )
        return
    raise RuntimeError(
        f"{path} is missing localizer keys: {sorted(missing)}"
    )


def assert_readout_blob(blob: dict, localizer: Localizer, *, path: str) -> int:
    """Raise unless ``blob`` is this build's ``(s, v)`` localizer. Returns kept_layer."""
    if list(blob.get("coord_order") or []) != list(COORD_ORDER):
        raise RuntimeError(
            f"{path} is a 3-point localizer.pt; "
            "run python -m neural_net.convert_to_sv"
        )
    if int(blob["hidden_size"]) != localizer.hidden_size:
        raise RuntimeError(
            f"localizer hidden_size {blob['hidden_size']} != "
            f"model {localizer.hidden_size}"
        )
    for key in ("dim", "refine_layers", "heads", "mlp_dim"):
        got = int(blob[key])
        want = int(getattr(localizer, key))
        if got != want:
            raise RuntimeError(
                f"localizer {key} is {got}, this build has {want}"
            )
    if "v_std_hidden_dim" in blob:
        got = int(blob["v_std_hidden_dim"])
        want = int(localizer.v_std_hidden_dim)
        if got != want:
            raise RuntimeError(
                f"localizer v_std_hidden_dim is {got}, this build has {want}"
            )
    return int(blob["kept_layer"])


class GemmaS2:
    """Loaded lazily. Call load, load_gemma, or load_all before prefill."""

    def __init__(
        self,
        model_key: str = "gemma-4-12b",
        checkpoint: str | None = None,
        kept_layer: int = KEPT_LAYER,
        *,
        sample_v: bool = True,
        v_std_override: float | None = None,
    ) -> None:
        self.model_key = model_key
        self.vl = VLModel(spec_for(model_key), checkpoint=checkpoint)
        self.kept_layer = int(kept_layer)
        self.sample_v = bool(sample_v)
        self.v_std_override = v_std_override
        self.last_v_std: torch.Tensor | None = None
        self.localizer: Localizer | None = None
        self.coord_embed: CoordEmbedder | None = None
        self._tap: LayerTap | None = None
        self._grid: torch.Tensor | None = None

    @property
    def hidden_size(self) -> int:
        if self.vl.model is None:
            raise RuntimeError("hidden_size called before the model was loaded")
        return _hidden_size(self.vl.model)

    def load(self) -> GemmaS2:
        """Load the HuggingFace base plus this instance's checkpoint, and
        a freshly initialized Localizer."""
        self.vl.load()
        self._build_readout()
        return self

    def _build_readout(self) -> None:
        if self.vl.model is None:
            raise RuntimeError("_build_readout called before the model was loaded")
        device = next(self.vl.model.parameters()).device
        size = self.hidden_size
        previous_loc = self.localizer
        previous_emb = self.coord_embed
        if self._tap is not None:
            self._tap.remove()
            self._tap = None
        if previous_emb is not None:
            previous_emb.uninstall()
        self.localizer = Localizer(size).to(device=device, dtype=torch.float32)
        self.coord_embed = CoordEmbedder(size).to(device=device, dtype=torch.float32)
        if previous_loc is not None and previous_loc.hidden_size == size:
            load_localizer_state(
                self.localizer, previous_loc.state_dict(), path="<in-memory localizer>",
            )
        if previous_emb is not None and previous_emb.hidden_size == size:
            self.coord_embed.load_state_dict(previous_emb.state_dict())
            self.coord_embed.enabled = previous_emb.enabled
        self._tap = LayerTap(self.vl.model, self.kept_layer)
        self.coord_embed.install(self.vl.model)
        self._grid = None
        self.last_v_std = None

    def prefill(
        self,
        encoded: dict[str, Any],
        prompt_codes: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        sample_v: bool | None = None,
        std_override: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Cached prefill. Returns (logits [B, V], coords [B, 4], past).

        ``prompt_codes`` is ``(coords [B, P, 4], positions [B, P])`` for
        prompt tokens that carry a coordinate code; see
        :func:`prefill_step`.
        """
        self._require_loaded()
        use_sample = self.sample_v if sample_v is None else bool(sample_v)
        use_override = self.v_std_override if std_override is None else std_override
        logits, coords, past, grid, v_std = _prefill_step_with_std(
            self.vl.model,
            self._tap,
            self.localizer,
            self.coord_embed,
            self.vl._move_inputs_to_model(encoded),
            prompt_codes,
            sample_v=use_sample,
            std_override=use_override,
            generator=generator,
        )
        self._grid = grid
        self.last_v_std = v_std
        return logits, coords, past

    def decode(
        self,
        token_ids: torch.Tensor,
        past: Any,
        seq_len: int,
        prev_coords: torch.Tensor | None = None,
        *,
        sample_v: bool | None = None,
        std_override: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """One cached decode step.

        token_ids is [B], the tokens just produced. seq_len is how many
        real tokens are already in the cache; the new token sits at that
        index. ``prev_coords`` is the previous step's ``[B, 4]``
        (``s``, then ``v``). While the embedder is disabled, passing it
        changes nothing. The returned coords are the Localizer output
        at the token just fed.
        """
        self._require_loaded()
        use_sample = self.sample_v if sample_v is None else bool(sample_v)
        use_override = self.v_std_override if std_override is None else std_override
        logits, coords, past_out, v_std = _decode_step_with_std(
            self.vl.model,
            self._tap,
            self.localizer,
            self.coord_embed,
            self._grid,
            token_ids,
            past,
            seq_len,
            prev_coords,
            sample_v=use_sample,
            std_override=use_override,
            generator=generator,
        )
        self.last_v_std = v_std
        return logits, coords, past_out

    def _forward(self, inputs: dict[str, Any]) -> tuple[torch.Tensor, Any]:
        return _cached_forward(self.vl.model, inputs)

    def _require_loaded(self) -> None:
        if (
            self.vl.model is None
            or self.localizer is None
            or self.coord_embed is None
            or self._tap is None
        ):
            raise RuntimeError(
                "GemmaS2 is not loaded; call load(), load_gemma(), or load_all()"
            )

    def _require_model(self) -> None:
        if self.vl.model is None:
            raise RuntimeError("Gemma is not loaded")

    def save_gemma(self, path: str | Path) -> None:
        """Write the Gemma slice and gemma_meta.json.

        PEFT adapters use save_pretrained. A bare base model writes
        gemma.pt, the full state dict.
        """
        self._require_model()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        from peft import PeftModel

        if isinstance(self.vl.model, PeftModel):
            self.vl.model.save_pretrained(path)
            fmt = "peft"
        else:
            torch.save(self.vl.model.state_dict(), path / "gemma.pt")
            fmt = "state_dict"
        write_gemma_meta(path, self.vl.spec, fmt)

    def load_gemma(self, path: str | Path) -> None:
        """Replace Gemma weights from a directory written by save_gemma.

        A readout that already matches the hidden size is kept.
        """
        path = Path(path)
        meta_path = path / "gemma_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"load_gemma: no gemma_meta.json under {path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fmt = meta.get("format")
        key = meta.get("model_key")
        if not key or fmt not in ("peft", "state_dict"):
            raise RuntimeError(
                "load_gemma: gemma_meta.json must have model_key and "
                f"format peft|state_dict, got {meta!r}"
            )
        previous_loc = self.localizer
        previous_emb = self.coord_embed
        self.model_key = key
        self.vl = VLModel(spec_for(key), checkpoint=None)
        self.vl.load()
        if fmt == "peft":
            from peft import PeftModel

            self.vl.model = PeftModel.from_pretrained(
                self.vl.model, str(path), is_trainable=False
            )
        else:
            weights = path / "gemma.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"load_gemma: missing {weights}")
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.vl.model.load_state_dict(state)
        self.vl.model.eval()
        self.localizer = previous_loc
        self.coord_embed = previous_emb
        self._build_readout()

    def _save_readout(self, path: Path) -> None:
        if self.localizer is None or self.coord_embed is None:
            raise RuntimeError("save called before the readout exists")
        write_readout(path, self.localizer, self.coord_embed, self.kept_layer)

    def load_localizer(self, path: str | Path) -> GemmaS2:
        """Read the Localizer bundle onto an already-loaded trunk.

        The directory holds ``localizer.pt``, ``coord_embed.pt``, and
        ``train_meta.json``. Gemma weights are not in this directory;
        ``load_snapshot`` chooses the trunk first, then calls this.
        """
        self._require_model()
        path = Path(path)
        for name in ("localizer.pt", "coord_embed.pt", "train_meta.json"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"load_localizer: missing {path / name}")
        self._load_readout_files(path)
        return self

    def _load_readout_files(self, path: Path) -> None:
        blob = torch.load(path / "localizer.pt", map_location="cpu", weights_only=True)
        if list(blob.get("coord_order") or []) != list(COORD_ORDER):
            raise RuntimeError(
                f"{path / 'localizer.pt'} is a 3-point localizer.pt; "
                "run python -m neural_net.convert_to_sv"
            )
        self.kept_layer = int(blob["kept_layer"])
        self._build_readout()
        assert self.localizer is not None
        assert_readout_blob(
            blob, self.localizer, path=str(path / "localizer.pt"),
        )
        load_localizer_state(
            self.localizer, blob["state_dict"], path=str(path / "localizer.pt"),
        )
        self.coord_embed.load(path / "coord_embed.pt")
        device = next(self.vl.model.parameters()).device
        self.localizer.to(device=device, dtype=torch.float32)
        self.coord_embed.to(device=device, dtype=torch.float32)

    def save_all(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.save_gemma(path / "gemma")
        self._save_readout(path)
        _write_json(path / "train_meta.json", {
            "trainer": "save_all",
            "gemma_base": None,
            "kept_layer": self.kept_layer,
            "model_key": self.model_key,
        })

    def load_all(self, path: str | Path) -> None:
        path = Path(path)
        self.load_gemma(path / "gemma")
        self.load_localizer(path)

    def save_snapshot(
        self,
        path: str | Path,
        *,
        gemma_base: str | None,
        trainer: str,
        extra: dict | None = None,
    ) -> None:
        """Write the Localizer bundle. Gemma weights only when unnamed."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._save_readout(path)
        meta = {
            "trainer": trainer,
            "gemma_base": gemma_base,
            "kept_layer": self.kept_layer,
            "model_key": self.model_key,
        }
        if extra:
            meta.update(extra)
        _write_json(path / "train_meta.json", meta)
        if gemma_base is None:
            self.save_gemma(path / "gemma")

    def load_snapshot(self, path: str | Path) -> GemmaS2:
        """Load one Localizer snapshot and leave the model in eval.

        Precedence for the trunk, with no fallback between branches:
        ``gemma/gemma_meta.json``, else ``adapter_config.json`` in the
        snapshot, else ``train_meta.json``'s ``gemma_base`` under
        ``weights/<model_key>/``. A directory that only has
        ``coord_head.pt`` is the sep24 linear head and is rejected.
        """
        path = Path(path)
        if (path / "coord_head.pt").is_file() and not (path / "localizer.pt").is_file():
            raise RuntimeError(
                f"{path} is a sep24 linear-head snapshot (coord_head.pt); "
                "the Localizer format needs localizer.pt"
            )
        for name in ("localizer.pt", "coord_embed.pt", "train_meta.json"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"load_snapshot: missing {path / name}")
        meta = json.loads((path / "train_meta.json").read_text(encoding="utf-8"))
        if (path / "gemma" / "gemma_meta.json").is_file():
            self.load_gemma(path / "gemma")
        elif (path / "adapter_config.json").is_file():
            if self.vl.model is None:
                self.load()
            self._unwrap_adapter()
            from peft import PeftModel

            self.vl.model = PeftModel.from_pretrained(
                self.vl.model, str(path), is_trainable=False
            )
            self.vl.model.eval()
        elif meta.get("gemma_base"):
            from neural_net.paths import weights_root

            base = weights_root() / self.model_key / str(meta["gemma_base"])
            if not (base / "adapter_config.json").is_file():
                raise FileNotFoundError(
                    f"load_snapshot: gemma_base {meta['gemma_base']!r} "
                    f"has no adapter_config.json under {base}"
                )
            if self.vl.model is None:
                self.load()
            self._unwrap_adapter()
            from peft import PeftModel

            self.vl.model = PeftModel.from_pretrained(
                self.vl.model, str(base), is_trainable=False
            )
            self.vl.model.eval()
        else:
            raise RuntimeError(
                f"load_snapshot: {path} has no gemma/, no adapter_config.json, "
                "and train_meta.json has no gemma_base"
            )
        self.load_localizer(path)
        return self

    def load_parts(
        self, gemma_path: str | Path, localizer_path: str | Path,
    ) -> GemmaS2:
        """Load the trunk and the readout from two directories.

        ``gemma_path`` is a ``save_gemma`` directory (``gemma_meta.json``)
        or a PEFT adapter (``adapter_config.json``). ``localizer_path``
        is a readout directory (``localizer.pt``, ``coord_embed.pt``,
        ``train_meta.json``). A directory that has both Gemma markers
        is rejected.

        The Localizer weights come from ``localizer_path``. When
        ``gemma_path`` also has ``coord_embed.pt``, that file is the
        coordinate code: a localizer run saves an untrained embedder
        beside ``localizer.pt``, and it must not replace the code the
        LoRA was trained against.
        """
        gemma_path = Path(gemma_path)
        has_meta = (gemma_path / "gemma_meta.json").is_file()
        has_adapter = (gemma_path / "adapter_config.json").is_file()
        if has_meta and has_adapter:
            raise RuntimeError(
                f"{gemma_path} has both gemma_meta.json and adapter_config.json"
            )
        if has_meta:
            self.load_gemma(gemma_path)
        elif has_adapter:
            if self.vl.model is None:
                self.load()
            self._unwrap_adapter()
            from peft import PeftModel

            self.vl.model = PeftModel.from_pretrained(
                self.vl.model, str(gemma_path), is_trainable=False
            )
            self.vl.model.eval()
        else:
            raise FileNotFoundError(
                f"{gemma_path} has neither gemma_meta.json nor adapter_config.json"
            )
        self.load_localizer(localizer_path)
        gemma_embed = gemma_path / "coord_embed.pt"
        if gemma_embed.is_file():
            assert self.coord_embed is not None
            self.coord_embed.load(gemma_embed)
            device = next(self.vl.model.parameters()).device
            self.coord_embed.to(device=device, dtype=torch.float32)
        return self

    def load_coord_checkpoint(self, path: str | Path) -> GemmaS2:
        """Load a coord-trainer directory: the LoRA plus ``coord_embed.pt``.

        The directory has ``adapter_config.json``, ``adapter_model.safetensors``,
        and ``coord_embed.pt``. It has no Localizer file. The Localizer module
        stays at its fresh initialization; a caller that draws its points
        should not. The coordinate file must have ``enabled`` set.
        """
        path = Path(path)
        for name in (
            "adapter_config.json", "adapter_model.safetensors", "coord_embed.pt",
        ):
            if not (path / name).is_file():
                raise FileNotFoundError(
                    f"load_coord_checkpoint: missing {path / name}"
                )
        if self.vl.model is None:
            self.load()
        self._unwrap_adapter()
        from peft import PeftModel

        self.vl.model = PeftModel.from_pretrained(
            self.vl.model, str(path), is_trainable=False
        )
        self.vl.model.eval()
        # This directory has no Localizer file. Drop any readout loaded
        # earlier so _build_readout does not copy it forward.
        self.localizer = None
        self._build_readout()
        assert self.coord_embed is not None and self.localizer is not None
        self.coord_embed.load(path / "coord_embed.pt")
        if not self.coord_embed.enabled:
            raise RuntimeError(f"{path / 'coord_embed.pt'} has enabled=False")
        device = next(self.vl.model.parameters()).device
        self.coord_embed.to(device=device, dtype=torch.float32)
        self.localizer.to(device=device, dtype=torch.float32)
        return self

    def _unwrap_adapter(self) -> None:
        """Drop a previously applied PEFT wrapper. Base weights stay as loaded."""
        from peft import PeftModel

        model = self.vl.model
        if not isinstance(model, PeftModel):
            return
        if self.coord_embed is not None:
            self.coord_embed.uninstall()
        if self._tap is not None:
            self._tap.remove()
            self._tap = None
        self.vl.model = model.get_base_model()
        self.vl.model.eval()
