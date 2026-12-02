# Sports Learning: Training the Localizer via Trunk-Scored RL (2026-12-02)

Extends [localizer-rl.md](localizer-rl.md) with the multi-stage "sports
learning" regimen built on two new primitives:

1. **Stochastic Localizer (`neural_net/localizer.py`):** `Localizer.forward_dist`
   predicts `(coords, cell_logits, v_std)`. `s` stays deterministic; `v` is an
   isotropic 2D Gaussian `N(mu_v, v_std^2 I)` sampled via `sample_v` (opt-in,
   off by default) and scored with exact log-density `v_log_prob` (including the
   `-log(v_std)` normalizing term so `v_std` receives valid policy gradients).
   `v_std_head` is a dedicated MLP (`(hidden_size + dim) -> 256 -> SiLU -> 1`,
   final linear zero-initialized with bias `log(0.05)`, clamped to
   `[1e-3, 0.5]`) reading `concat(q_norm(query), attended[..., 1, :])`.
   Reading the full 3840-dim layer-24 query directly lets `v_std_head` see
   prompt cues (`"showtime"` vs. `"experimenting"`, prior critiques) without
   competing with `q_proj`'s spatial attention capacity, and lets Stage 1 freeze
   the mean path (`refine`, `q_proj`, `offset`) for zero drift in `mu`.
2. **`[MARK]` visual-feedback tool (`neural_net/loop.py`, `neural_net/render.py`,
   `neural_net/s2_session.py`):** Emitting `[MARK]` places a bright-blue
   gold-sized dot (`MARK_COLOR = (0, 128, 255)`) at the sampled `v`, replaces
   the prompt's image slot in-place, re-prefills the message prefix (refreshing
   Gemma's KV cache and the Localizer's `grid`), and continues decoding
   seamlessly. A single active mark persists across turns until `[MOVE]` runs
   (using the mark's `v` for S1 and clearing the mark) or `new_game()`. S1's
   `WallCache` never renders the blue dot.

---

## Core Paradigm: Frozen Trunk as Coach, Localizer as Motor Policy

Keep the Gemma trunk frozen throughout Localizer RL. The trunk acts as the
**coach / judge** that inspects visual outcomes (a `[MARK]` blue dot on the
board, or an S1 move trajectory) and supplies a score or directional critique;
the Localizer acts as the **motor / attention learner** whose continuous
distribution `N(mu_v, v_std^2 I)` explores and refines where to aim.

Why keep the trunk frozen:
- Avoids the Goal 15 role-bleed failure (`FUTURE_GOALS.md` goal 15), where heavy
  player SFT overrides non-player reasoning on board inputs.
- Keeps the training loop lightweight (~1.1M params in `v_std_head`, ~11M total
  in `Localizer`), so inner rollouts and GRPO groups are cheap on one 96 GB GPU.
- Preserves the frozen `CoordEmbedder` representation that Gemma already reads.

---

## Stage 1 — Mode-Switched Exploration (`showtime` vs. `experimenting`)

**Objective:** Teach `v_std_head` to adjust exploration width on demand from
natural-language cues in the prompt, while leaving `mu` accuracy untouched.

### Data & triggers
Pair existing S2 boards/tasks (`s2_weekend_eval.py` families: look, move,
shift, `[MARK]`) with two prompt regimes (mixed 50/50 per batch):
- **Showtime / precision mode** (`"showtime"`, `"confident"`, `"be precise"`,
  `"lock in"`, plus **ordinary unlabeled play prompts** so normal play stays
  tight):
  - Target `sigma_low` = `0.01–0.02`, or empirical per-example residual
    `clamp(||v_hat - v_true|| / sqrt(2), 0.005, 0.03)` so `v_std` calibrates to
    actual precision.
- **Experimenting / exploration mode** (`"experimenting"`, `"explore"`,
  `"try around"`, `"practice"`, `"test different spots"`):
  - Target `sigma_high` = `0.10–0.15` (optionally a third `"wide search"` tier
    at `0.25–0.35` if broad exploration is needed later).

### Loss & freezing
- Trunk frozen; `CoordEmbedder` frozen.
- **Option A (recommended first cut — zero `mu` drift):** Freeze `Localizer`'s
  mean path (`in_norm`, `in_proj`, `refine`, `q_norm`, `q_proj`, `offset`) and
  train **only `v_std_head`** with:
  `L_std = (log(v_std) - log(sigma_target))^2`
  evaluated at the reply action tokens (last prompt token + reply tokens).
- **Option B (joint calibration):** Unfreeze all of `Localizer` and add
  `L_std` (weight ~0.25–0.5) alongside the existing supervised `s`/`v` L2 +
  cell-CE losses so `mu` stays anchored.

### Exit gates (before Stage 2)
1. Separation ratio on held-out boards: `mean(v_std | experimenting) / mean(v_std | showtime) >= 4.0`.
2. Generalization to **unseen trigger synonyms** held out from training (e.g.
   `"game time"` vs. `"fooling around"`): separation ratio `>= 3.0`.
3. `mu` RMS on `gaze/game`, `look_move`, and `shift` unchanged (within `0.002`
   board units of start checkpoint).
4. Unlabeled default play prompts stay in the low-std regime (`<= 0.025`).

---

## Stage 2 — Trunk-Scored `[MARK]` RL (Visual Self-Supervised Aiming)

**Objective:** Improve `mu_v` and adapt `v_std` using only the frozen trunk's
visual judgment of `[MARK]` blue dots — no ground-truth `v` labels required
(so this generalizes to novel targets, relative descriptions, and S1-offset
aim points).

### Mandatory pre-gate: calibrate the trunk judge first
Before trusting trunk-only rewards in an unattended RL loop, measure the judge
on 100 boards with synthetic blue dots at known distances from the target
(on-target, near-miss, far-miss, left/right/above/below) against engine
Settings:
- Verify rank correlation between trunk score and `-||mark - target||` (require
  Spearman `rho >= 0.75` and binary hit precision/recall `>= 0.85`).
- Compare scoring with the current trained trunk vs. **raw `gemma-4-12B-it`**
  (via PEFT `disable_adapter()`) or `gemma-4-31B-it`. Because of Goal 15
  sycophancy on the trained trunk and known directional limits on 12B vision,
  using the base trunk (or an ensemble/hybrid engine check during initial
  debugging) prevents reward hacking.

### Rollout & GRPO update
1. **Shared stage-A prefill:** Run the prompt in `"experimenting"` mode with a
   `[MARK]` instruction once per board to obtain the layer-24 `grid` and `query`
   at the `]` token (reuses `s2_pretraining_localizer.py`'s stage-A caching).
2. **Group sampling (`K = 4–8`):** Sample `v_1 ... v_K` via `sample_v` using
   the Localizer's predicted `(mu_v, v_std)` (high std from Stage 1).
3. **Visual scoring:** For each `v_k`, render `draw_mark(base_frame, v_k, gold_r)`
   and query the frozen judge (clean prompt, thinking off or fixed short rubric,
   greedy): e.g., numeric score `0–10` or discrete `{miss=0, close=0.5, hit=1}`
   for whether the bright-blue dot sits on the requested target.
4. **Advantage & loss:**
   - Group-relative advantage `A_k = (r_k - mean(r)) / (std(r) + 1e-6)` (skip
     groups where all `K` rewards are identical).
   - Replay `(grid, query)` with gradients enabled on `Localizer` and compute
     `log_pi_k = v_log_prob(v_k, mu_v, v_std)`.
   - Use **PPO ratio clipping** (`clip(exp(log_pi - log_pi_old), 1-eps, 1+eps)`)
     or **positive-only RWR** (drop/clamp negative `A_k` to `0` so L2 does not
     diverge, per [localizer-rl.md](localizer-rl.md) §1).
   - Add an **anchor term** `lambda_anchor * ||mu_v - mu_sft||^2` + Stage-1
     `s` supervision + Stage-1 `L_std` replay on a small slice (~10–20% of
     steps) so `s` never drifts, `v` stays inside `CoordEmbedder`'s distribution,
     and `"showtime"` / `"experimenting"` separation does not collapse.
   - Because `v_log_prob` includes `-log(v_std)`, winning distant samples widen
     `v_std` while consistent hits tighten `v_std` naturally.

### Exit gates
- Held-out `[MARK]` distance to target decreases in `"showtime"` mode without
  hurting supervised `s` RMS or Stage-1 mode separation.

---

## Stage 3 — Iterative `[MARK]` -> Directional Critique -> Re-`[MARK]` -> `[MOVE]`

**Objective:** Turn `[MARK]` persistence across turns into closed-loop visual
self-correction, matching the target workflow:

1. **Turn 1 (or first `[MARK]`):** Model emits `[MARK]` (sampling `v_1`). Blue
   dot stays on the board in the next scene (or replaces the image slot
   mid-message).
2. **Turn 2 (critique):** User or self-prompt asks *"Was the blue mark to the
   right or the left (or above/below) of the intended target?"* The trunk
   inspects the blue dot relative to the gold/exit and states the direction of
   the error.
3. **Turn 2/3 (corrective `[MARK]` -> `[MOVE]`):** Model emits a second `[MARK]`
   (sampling `v_2`, which replaces the blue dot). Because Gemma's layer-24
   `query` at the second `[MARK]` attends to BOTH the blue-dot image AND the
   critique text, the Localizer learns to shift `v_2` opposite the reported
   error. Once aligned, `[MOVE]` executes S1 toward `v_2` and clears the mark.

### Rewards & training
- **Step improvement reward:** `r_step = score(v_2) - score(v_1)` (positive
  when the re-mark moves closer / improves trunk score), plus a terminal bonus
  for `[MOVE]` success (`collected` or `exited`).
- **Two-level credit assignment:**
  - Localizer RL at each `[MARK]` `]` token (using `v_log_prob` on `v_1` and
    `v_2`, weighted by discounted step + terminal advantage).
  - Optional SFT/RL on the trunk *only* if directional critique accuracy is
    weak — kept separate and gated by Goal 15 role-obedience probes.

---

## Stage 4 — S1-in-the-Loop Sports Practice (Motor Optimization)

**Objective:** Optimize `v` directly for S1 controller execution (where the best
aim point can differ from the geometric center of a gold or exit due to wall
clearance, approach angle, and the `S1_NOOP_STOP` rule — see
[localizer-rl.md](localizer-rl.md) §4–§5).

### Loop
1. Prompt in `"experimenting"` mode; sample `K = 4–8` candidate `v_k` points at
   `[MARK]` or `[MOVE]`.
2. For each `v_k`, rebuild the deterministic board via
   `game_from_settings_dict(start_settings)` and run `run_s1_window` with a
   shortened training cap (e.g. `seconds = 2.0–3.0`) on S1's clean `WallCache`.
3. Reward:
   - Gold target: `1.0` on `collected > 0`, minus small step penalty
     `0.002 * n_steps`, plus shaped proximity `-final_dist` when missed (or
     trunk score on the post-window board).
   - Exit target (`gold_remaining == 0`): `1.0` on `exited`, minus step penalty.
4. Update `Localizer` with GRPO / clipped RWR + Stage-1 anchor replay.
5. **Evaluate in `"showtime"` mode** (low std, or deterministic mean) under the
   full `S1_WINDOW_SECONDS = 10.0` cap on held-out boards.

---

## Future Extension: Multimodal Exploration via `cell_logits`

An isotropic Gaussian explores unimodally around `mu_v`, which is ideal for
aim refinement, shift corrections, and S1 motor offsets. If a later task needs
**multimodal cross-board exploration** (jumping between distinct golds or exits
when `mu_v` is on the wrong object), extend `Localizer.forward_dist` with a
learned temperature head on the existing 16x16 `cell_logits [B, Q, 2, 256]`:
sample a grid cell from `softmax(cell_logits / tau)` and refine within the cell
using the continuous offset head.
