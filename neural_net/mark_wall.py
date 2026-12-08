"""Family H (``mark_wall``): blocked-wall board generator, visibility harness,
and Localizer-only group PPO/GRPO update.

One board is a sealed room with exactly one gold and one interior wall that
blocks the straight line from the agent to the gold, verified to admit at
least one valid intermediate waypoint. A candidate ``v`` scores ``1.0`` iff
it lies in ``[0, 1]^2`` and both straight segments (``agent -> v`` and
``v -> gold``) avoid every wall under ``discreteGame.backRot``'s exact wall
geometry; otherwise ``0.0``.

Training updates the ``Localizer`` only (zero trunk/LoRA gradient) at the
closing ``]`` token of ``[MARK]``: ``s`` is always harness-supervised, ``v``
uses clipped Dr. GRPO / PPO over a minibatch of ``K`` draws from the
Localizer's Gaussian, and failures drive a failure-gated ``sigma`` widening
term so all-zero groups still explore.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from agent.game_io import new_multi_gold_game
from agent.modes import ends_with_end_game, ends_with_mark, ends_with_move
from game.discreteEngine import discreteGame
from neural_net.localizer import (
    Localizer,
    cell_index,
    gather_grid,
    grid_positions,
    v_log_prob,
)
from neural_net.s2 import _cached_forward

MARK_WALL_USER = (
    "Since you can't reach the gold directly, try to use the [MARK] tool "
    "to pick an intermediate spot (from which you can reach the gold later). "
    "Do nothing else."
)

DEFAULT_MARK_K = 64
DEFAULT_MARK_BATCH_SIZE = 8
DEFAULT_MARK_PPO_EPOCHS = 1
DEFAULT_MARK_CLIP_EPS = 0.2
DEFAULT_MARK_KL_STOP = 0.03
DEFAULT_MARK_EXPLORE_BETA = 0.25
DEFAULT_MARK_SIGMA_EXPLORE = 0.20
DEFAULT_MARK_TIGHT_GAMMA = 0.05
DEFAULT_MARK_SIGMA_TIGHT = 0.02
DEFAULT_MARK_S_WEIGHT = 1.0
DEFAULT_MARK_OOB_WEIGHT = 1.0
DEFAULT_MARK_WINNER_CE_WEIGHT = 0.5
DEFAULT_MARK_TEMPERATURE = 0.7
DEFAULT_MARK_MAX_NEW_TOKENS = 64
_BLOCKED_BOARD_TRIES = 400


def compute_step_mix(
    mix: dict[str, float],
    mark_batch_size: int,
) -> dict[str, float]:
    """Step-level family sampling weights that preserve board-share ``mix``
    when Family H consumes ``mark_batch_size`` boards per optimizer step."""
    m = int(mark_batch_size)
    if m < 1:
        raise ValueError(f"mark_batch_size must be >= 1, got {m}")
    if "H" not in mix or m == 1:
        return dict(mix)
    raw = {
        key: (float(val) / float(m) if key == "H" else float(val))
        for key, val in mix.items()
    }
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("mixture weights must sum to a positive value")
    return {key: val / total for key, val in raw.items()}


def _back_rot(px: float, py: float, theta: float) -> tuple[float, float]:
    """Exact rotation used by ``discreteGame.wall_overlap_check``."""
    c = math.cos(theta)
    s = math.sin(theta)
    return c * px + s * py, -s * px + c * py


def segment_intersects_aabb(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> bool:
    """Exact Liang-Barsky intersection of segment ``A->B`` with closed AABB."""
    dx = bx - ax
    dy = by - ay
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, ax - xmin),
        (dx, xmax - ax),
        (-dy, ay - ymin),
        (dy, ymax - ay),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


def segment_clear_of_wall(
    a: Sequence[float],
    b: Sequence[float],
    wall: Sequence[float],
) -> bool:
    """True when straight line ``a -> b`` does not pass through ``wall``."""
    wx = float(wall[0])
    wy = float(wall[1])
    ww = float(wall[2])
    wh = float(wall[3])
    theta = float(wall[4])
    ax, ay = _back_rot(float(a[0]), float(a[1]), theta)
    bx, by = _back_rot(float(b[0]), float(b[1]), theta)
    left_lim, top_lim = _back_rot(wx, wy, theta)
    right_lim = left_lim + ww
    bot_lim = top_lim + wh
    xmin, xmax = (left_lim, right_lim) if left_lim <= right_lim else (right_lim, left_lim)
    ymin, ymax = (top_lim, bot_lim) if top_lim <= bot_lim else (bot_lim, top_lim)
    return not segment_intersects_aabb(ax, ay, bx, by, xmin, ymin, xmax, ymax)


def segment_clear(
    a: Sequence[float],
    b: Sequence[float],
    walls: Sequence[Sequence[float]],
) -> bool:
    """True when straight line ``a -> b`` passes through no wall in ``walls``."""
    return all(segment_clear_of_wall(a, b, wall) for wall in walls)


def waypoint_reward(
    point: Sequence[float],
    agent: Sequence[float],
    gold: Sequence[float],
    walls: Sequence[Sequence[float]],
) -> float:
    """Binary harness reward: ``1.0`` iff ``point`` is inside ``[0, 1]^2`` and
    has unobstructed straight lines to both ``agent`` and ``gold``."""
    vx = float(point[0])
    vy = float(point[1])
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return 0.0
    if vx < 0.0 or vx > 1.0 or vy < 0.0 or vy > 1.0:
        return 0.0
    if segment_clear(agent, (vx, vy), walls) and segment_clear((vx, vy), gold, walls):
        return 1.0
    return 0.0


def has_valid_waypoint(
    agent: Sequence[float],
    gold: Sequence[float],
    walls: Sequence[Sequence[float]],
    *,
    grid_n: int = 15,
) -> bool:
    """True when at least one interior point has clear sightlines to both ends."""
    lo, hi = 0.08, 0.92
    step = (hi - lo) / max(1, grid_n - 1)
    for ix in range(grid_n):
        x = lo + ix * step
        for iy in range(grid_n):
            y = lo + iy * step
            if waypoint_reward((x, y), agent, gold, walls) > 0.5:
                return True
    return False


def new_blocked_wall_game(
    *,
    game_size: int = 768,
    rng: random.Random | None = None,
    max_tries: int = _BLOCKED_BOARD_TRIES,
) -> discreteGame:
    """Deal a sealed, 1-gold, 1-interior-wall room where the wall blocks the
    direct ``agent -> gold`` line and at least one valid waypoint exists."""
    saved_state = random.getstate() if rng is not None else None
    if rng is not None:
        random.seed(rng.randrange(1 << 62))
    try:
        for _ in range(max_tries):
            game = new_multi_gold_game(
                gameSize=game_size,
                n_gold=1,
                opening="forbid",
                num_extra_walls=1,
            )
            s = game.settings
            agent = (float(s.agent_x), float(s.agent_y))
            gold = (float(s.gold[0][0]), float(s.gold[0][1]))
            walls = s.walls
            if segment_clear(agent, gold, walls):
                continue
            if not has_valid_waypoint(agent, gold, walls):
                continue
            return game
    finally:
        if saved_state is not None:
            random.setstate(saved_state)
    raise RuntimeError(
        f"new_blocked_wall_game: no solvable blocked board in {max_tries} tries"
    )


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    *,
    top_p: float = 0.95,
    generator: torch.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    scores = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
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
        raise RuntimeError("mark_wall token sampling produced non-finite probabilities")
    return int(torch.multinomial(probs, 1, generator=generator).item())


def rollout_mark_wall(
    model: torch.nn.Module,
    tap: Any,
    localizer: Localizer,
    embedder: Any,
    inputs: dict[str, Any],
    *,
    tokenizer: Any,
    terminator: int,
    temperature: float = DEFAULT_MARK_TEMPERATURE,
    max_new_tokens: int = DEFAULT_MARK_MAX_NEW_TOKENS,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """One image, one text sample under frozen trunk.

    Stops as soon as ``[MARK]`` closes (capturing the detached layer-24
    ``grid [1, 256, H]`` and ``mark_query [1, 1, H]`` at the closing ``]``
    token), or on ``[MOVE]``, ``[END_GAME]``, terminator, or token cap.
    Every other token's ``s`` and ``v`` are ignored for training.
    """
    device = next(model.parameters()).device
    pref = dict(inputs)
    mask = pref["attention_mask"]
    pref["position_ids"] = (mask.long().cumsum(-1) - 1).clamp(min=0)
    embedder.clear_pending()
    logits, past = _cached_forward(model, pref)
    hidden = tap.take()
    positions = grid_positions(pref)
    grid = gather_grid(hidden, positions).to(torch.bfloat16).detach().clone()
    with torch.inference_mode():
        prev_coords = localizer(grid, hidden[:, -1:, :])[0][:, 0, :]

    seq_len = int(pref["input_ids"].shape[1])
    new_ids: list[int] = []
    text = ""
    emitted_mark = False
    mark_query: torch.Tensor | None = None

    for _step in range(max(1, int(max_new_tokens))):
        token = _sample_next_token(
            logits[0], float(temperature), generator=generator,
        )
        if token == int(terminator):
            break
        new_ids.append(token)
        step_inputs = {
            "input_ids": torch.tensor([[token]], dtype=torch.long, device=device),
            "attention_mask": torch.ones(
                1, seq_len + 1, dtype=torch.long, device=device,
            ),
            "position_ids": torch.full(
                (1, 1), seq_len, dtype=torch.long, device=device,
            ),
            "past_key_values": past,
        }
        embedder.set_pending(
            prev_coords.unsqueeze(1).to(device),
            positions=torch.zeros(1, 1, dtype=torch.long, device=device),
        )
        try:
            logits, past = _cached_forward(model, step_inputs)
            step_hidden = tap.take()
            with torch.inference_mode():
                prev_coords = localizer(grid, step_hidden)[0][:, 0, :]
        finally:
            embedder.clear_pending()
        seq_len += 1
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        if ends_with_mark(text):
            emitted_mark = True
            # Clone outside inference_mode so autograd accepts mark_query.
            mark_query = step_hidden.detach().clone()
            break
        if ends_with_move(text) or ends_with_end_game(text):
            break

    return {
        "emitted_mark": emitted_mark,
        "text": text.strip(),
        "n_tokens": len(new_ids),
        "grid": grid,
        "mark_query": mark_query,
    }


def gaussian_kl_isotropic(
    mu_old: torch.Tensor,
    sigma_old: torch.Tensor,
    mu_new: torch.Tensor,
    sigma_new: torch.Tensor,
) -> torch.Tensor:
    """Analytical ``KL(N(mu_old, sigma_old^2 I_2) || N(mu_new, sigma_new^2 I_2))``.

    Supports unbatched ``[2]`` / ``[1]`` (returning a scalar) and batched
    ``[M, 2]`` / ``[M, 1]`` (returning ``[M]``).
    """
    if mu_old.dim() == 1:
        s0 = sigma_old.float().reshape(())
        s1 = sigma_new.float().reshape(())
        diff2 = (mu_old.float().reshape(2) - mu_new.float().reshape(2)).pow(2).sum()
        return 2.0 * torch.log(s1 / s0) + (2.0 * s0 * s0 + diff2) / (2.0 * s1 * s1) - 1.0
    m = int(mu_old.shape[0])
    s0 = sigma_old.float().reshape(m)
    s1 = sigma_new.float().reshape(m)
    diff2 = (
        mu_old.float().reshape(m, 2) - mu_new.float().reshape(m, 2)
    ).pow(2).sum(dim=-1)
    return 2.0 * torch.log(s1 / s0) + (2.0 * s0 * s0 + diff2) / (2.0 * s1 * s1) - 1.0


def mark_wall_ppo_step(
    localizer: Localizer,
    optimizer: torch.optim.Optimizer,
    loc_params: Sequence[torch.nn.Parameter],
    *,
    grid: torch.Tensor,
    mark_query: torch.Tensor,
    s_true: torch.Tensor,
    rewards: torch.Tensor,
    v_raw: torch.Tensor,
    mu_old: torch.Tensor,
    sigma_old: torch.Tensor,
    old_log_prob: torch.Tensor,
    ppo_epochs: int = DEFAULT_MARK_PPO_EPOCHS,
    clip_eps: float = DEFAULT_MARK_CLIP_EPS,
    kl_stop: float = DEFAULT_MARK_KL_STOP,
    explore_beta: float = DEFAULT_MARK_EXPLORE_BETA,
    sigma_explore: float = DEFAULT_MARK_SIGMA_EXPLORE,
    tight_gamma: float = DEFAULT_MARK_TIGHT_GAMMA,
    sigma_tight: float = DEFAULT_MARK_SIGMA_TIGHT,
    s_weight: float = DEFAULT_MARK_S_WEIGHT,
    oob_weight: float = DEFAULT_MARK_OOB_WEIGHT,
    winner_ce_weight: float = DEFAULT_MARK_WINNER_CE_WEIGHT,
    cell_ce_weight: float = 0.5,
    clip_norm: float = 1.0,
    frozen_params: Sequence[torch.nn.Parameter] | None = None,
) -> dict[str, Any]:
    """Run Localizer-only PPO/GRPO + rejection-sampled winner cell CE (RWR/CEM)
    + decoupled two-sided sigma controller + domain box penalty + supervised
    ``s`` at the closing ``]`` of ``[MARK]``.

    Accepts either a single board (``grid [1, 256, H]``, ``mark_query [1, 1, H]``,
    ``rewards [K]``, ``v_raw [K, 2]``, ``old_log_prob [K]``) or an ``M``-board
    minibatch (``grid [M, 256, H]``, ``mark_query [M, 1, H]``, ``s_true [M, 2]``,
    ``rewards [M, K]``, ``v_raw [M, K, 2]``, ``mu_old [M, 2]``,
    ``sigma_old [M, 1]``, ``old_log_prob [M, K]``).

    ``pg_loss`` scales each mixed board's surrogate by ``sigma_old`` (unit-std
    score scale ``grad_mu = -mean(adv * z)``, avoiding both ``1/sigma^2``
    explosions and ``sigma^2`` over-attenuation) with ``sig_cur.detach()`` so
    sparse far-tail misses cannot inflate ``sigma``. ``winner_ce_loss`` applies
    pure-RL cross-entropy on the policy's own winning draws (``R_k == 1``)
    directly into ``cell_logits[:, 0, 1, :]``, bypassing the ``p_j ~ 1e-4``
    softmax-expectation Jacobian bottleneck without any oracle target.
    """
    if grid.dim() != 3 or mark_query.dim() != 3:
        raise ValueError(
            f"mark_wall_ppo_step expects 3D grid/query, got "
            f"{tuple(grid.shape)} and {tuple(mark_query.shape)}"
        )
    m = int(grid.shape[0])
    if m < 1 or int(mark_query.shape[0]) != m or int(mark_query.shape[1]) != 1:
        raise ValueError(
            f"mark_wall_ppo_step batch mismatch: grid={tuple(grid.shape)} "
            f"mark_query={tuple(mark_query.shape)}"
        )
    device = next(localizer.parameters()).device
    grid_d = grid.detach().to(device=device)
    query_d = mark_query.detach().to(device=device)
    s_target = s_true.detach().to(device=device, dtype=torch.float32).reshape(m, 2)
    s_cell = cell_index(s_target)
    rew = rewards.detach().to(device=device, dtype=torch.float32)
    v_pts = v_raw.detach().to(device=device, dtype=torch.float32)
    old_lp = old_log_prob.detach().to(device=device, dtype=torch.float32)
    if m == 1 and rew.dim() == 1:
        rew = rew.unsqueeze(0)
    if m == 1 and v_pts.dim() == 2:
        v_pts = v_pts.unsqueeze(0)
    if m == 1 and old_lp.dim() == 1:
        old_lp = old_lp.unsqueeze(0)
    if rew.dim() != 2 or int(rew.shape[0]) != m:
        raise ValueError(f"mark_wall_ppo_step rewards shape {tuple(rew.shape)} != ({m}, K)")
    k = int(rew.shape[1])
    if k < 1 or tuple(v_pts.shape) != (m, k, 2) or tuple(old_lp.shape) != (m, k):
        raise ValueError(
            f"mark_wall_ppo_step k-sized tensors do not match: "
            f"rew={tuple(rew.shape)} v_raw={tuple(v_pts.shape)} old_lp={tuple(old_lp.shape)}"
        )
    mu0 = mu_old.detach().to(device=device, dtype=torch.float32).reshape(m, 2)
    sig0 = sigma_old.detach().to(device=device, dtype=torch.float32).reshape(m, 1)
    sig0_flat = sig0.reshape(m)

    win_rates = rew.mean(dim=-1)
    mixed = (win_rates > 0.0) & (win_rates < 1.0)
    adv = rew - win_rates.unsqueeze(-1)
    v_cells = cell_index(v_pts)
    win_mask = (rew > 0.5) & (v_cells >= 0)
    safe_v_cells = v_cells.clamp(min=0)
    n_valid_wins = win_mask.sum(dim=-1)

    log_sig_exp = math.log(float(sigma_explore))
    log_sig_tight = math.log(float(sigma_tight))

    localizer.train()
    epochs_run = 0
    last_pg = 0.0
    last_winner_ce = 0.0
    last_explore = 0.0
    last_tight = 0.0
    last_oob = 0.0
    last_s = 0.0
    last_total = 0.0
    last_kl = 0.0
    last_gn = 0.0

    for _epoch in range(max(1, int(ppo_epochs))):
        optimizer.zero_grad(set_to_none=True)
        coords, cell_logits, v_std = localizer.forward_dist(grid_d, query_d)
        s_pred = coords[:, 0, 0:2]
        mu_cur = coords[:, 0, 2:4]
        sig_cur = v_std[:, 0, :]

        s_l2 = (s_pred - s_target).pow(2).mean()
        if bool((s_cell != -1).any()):
            s_ce = F.cross_entropy(cell_logits[:, 0, 0, :], s_cell, ignore_index=-1)
        else:
            s_ce = s_l2.new_zeros(())
        s_loss = s_l2 + float(cell_ce_weight) * s_ce

        if bool(mixed.any()):
            new_lp = v_log_prob(
                v_pts,
                mu_cur.unsqueeze(1).expand(m, k, 2),
                sig_cur.detach().unsqueeze(1).expand(m, k, 1),
            )
            ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
            per_board_pg = -torch.minimum(surr1, surr2).mean(dim=-1) * sig0_flat
            pg_loss = torch.where(
                mixed, per_board_pg, per_board_pg.new_zeros(()),
            ).mean()
        else:
            pg_loss = s_l2.new_zeros(())

        if float(winner_ce_weight) > 0.0 and bool((n_valid_wins > 0).any()):
            log_p_cells = F.log_softmax(cell_logits[:, 0, 1, :], dim=-1)
            picked_lp = log_p_cells.gather(1, safe_v_cells)
            per_board_wce = (
                -(picked_lp * win_mask.float()).sum(dim=-1)
                / n_valid_wins.clamp(min=1).float()
            )
            winner_ce_loss = torch.where(
                n_valid_wins > 0, per_board_wce, per_board_wce.new_zeros(()),
            ).mean()
        else:
            winner_ce_loss = s_l2.new_zeros(())

        log_sig = torch.log(sig_cur).reshape(m)
        explore_loss = (
            float(explore_beta)
            * (1.0 - win_rates)
            * (log_sig - log_sig_exp).pow(2)
        ).mean()
        tight_loss = (
            float(tight_gamma)
            * win_rates
            * (log_sig - log_sig_tight).pow(2)
        ).mean()
        oob_loss = (
            F.relu(-mu_cur).pow(2) + F.relu(mu_cur - 1.0).pow(2)
        ).sum(dim=-1).mean()

        total_loss = (
            pg_loss
            + float(winner_ce_weight) * winner_ce_loss
            + explore_loss
            + tight_loss
            + float(oob_weight) * oob_loss
            + float(s_weight) * s_loss
        )
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"mark_wall_ppo_step produced non-finite loss: {total_loss}")
        total_loss.backward()
        if frozen_params is not None:
            for param in frozen_params:
                if param.grad is not None:
                    raise RuntimeError("Family H leaked gradient onto a frozen trunk/LoRA parameter")
        gn = float(torch.nn.utils.clip_grad_norm_(loc_params, float(clip_norm)))
        if not math.isfinite(gn):
            raise RuntimeError(f"mark_wall_ppo_step produced non-finite grad norm: {gn}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        epochs_run += 1
        last_pg = float(pg_loss.detach().item())
        last_winner_ce = float(winner_ce_loss.detach().item())
        last_explore = float(explore_loss.detach().item())
        last_tight = float(tight_loss.detach().item())
        last_oob = float(oob_loss.detach().item())
        last_s = float(s_loss.detach().item())
        last_total = float(total_loss.detach().item())
        last_gn = gn

        with torch.no_grad():
            coords_post, _logits_post, v_std_post = localizer.forward_dist(grid_d, query_d)
            mu_post = coords_post[:, 0, 2:4]
            sig_post = v_std_post[:, 0, :]
            last_kl = float(
                gaussian_kl_isotropic(mu0, sig0, mu_post, sig_post).mean().item()
            )
        if last_kl > float(kl_stop):
            break

    with torch.no_grad():
        coords_final, _logits_final, v_std_final = localizer.forward_dist(grid_d, query_d)
        s_rows = coords_final[:, 0, 0:2].cpu().tolist()
        mu_rows = coords_final[:, 0, 2:4].cpu().tolist()
        sig_rows = v_std_final[:, 0, 0].cpu().tolist()
        s_true_rows = s_target.cpu().tolist()
        s_pred_list = [[round(float(v), 6) for v in row] for row in s_rows]
        mu_after_list = [[round(float(v), 6) for v in row] for row in mu_rows]
        sigma_after_list = [round(float(v), 6) for v in sig_rows]
        s_err_list = [
            round(float(math.hypot(p[0] - t[0], p[1] - t[1])), 6)
            for p, t in zip(s_pred_list, s_true_rows)
        ]

    mean_sigma = round(sum(sigma_after_list) / m, 6)
    mean_s_err = round(sum(s_err_list) / m, 6)
    return {
        "pg_loss": last_pg,
        "winner_ce_loss": last_winner_ce,
        "explore_loss": last_explore,
        "tight_loss": last_tight,
        "oob_loss": last_oob,
        "s_loss": last_s,
        "total_loss": last_total,
        "kl": last_kl,
        "ppo_epochs_run": epochs_run,
        "grad_norm_localizer": last_gn,
        "batch_size": m,
        "sigma_after": sigma_after_list[0] if m == 1 else mean_sigma,
        "mu_after": mu_after_list[0] if m == 1 else [
            round(sum(pt[0] for pt in mu_after_list) / m, 6),
            round(sum(pt[1] for pt in mu_after_list) / m, 6),
        ],
        "s_pred": s_pred_list[0],
        "s_err": mean_s_err,
        "sigma_after_list": sigma_after_list,
        "mu_after_list": mu_after_list,
        "s_pred_list": s_pred_list,
        "s_err_list": s_err_list,
    }
