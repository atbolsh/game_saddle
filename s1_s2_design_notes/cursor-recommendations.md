# Cursor recommendations (2026-09-21; renamed 2026-09-29)

Locked answers to the questions in `INSTRUCTIONS.md`, plus the S1
shape agreed after that note. Sharing S1's convolutional backbone
with Gemma is a later option, written at the end of section 1.
Amended the same day: the checkpoint decision in section 2 is his
call, recorded disagree-and-commit; section 4 (S2 vision placement)
is new. Section 8 (2026-09-29) is shelved: his call is to try
improvised fixes first, recorded disagree-and-commit.

## 1. S1

A small classifier, not a Helix decoder. Helix's 80M transformer
exists to turn a language latent into dozens of continuous joint
commands. This S1 emits one of four classes per tick.

- **Backbone.** A convolutional net on the order of ResNet-18 (~11M),
  owned by S1, initialized from image pretraining. The board is
  768×768; the red eye is about 31 pixels across. Gemma 4 12B's
  `embed_vision` mixes each 48×48 patch into one vector and has no
  attention inside the patch, so it is the wrong front-end for
  reading which way the sprite faces (Gemma Team, arXiv:2607.02770;
  the 12B replaces the 550M / 27-layer encoder used by the other
  Gemma 4 sizes).
- **Keep the spatial map.** Do not globally pool it away. Project the
  target point `(x, y)` — a vector, not a word — up to the feature
  width and use it as one query over the cells. One attention pool,
  then a linear layer to four logits and a softmax.
- **Actions.** noop, CLOCK, ANTICLOCK, FORWARD. One primitive per
  tick. A counted turn is many ticks. No action chunk: a chunk cannot
  abort when the frame changes (that is how π0 buys 50 Hz; Black et
  al., arXiv:2410.24164).
- **First SFT.** Rendered board, fake target floats, the oracle's next
  primitive. Facing is only in the picture, so the frame is in every
  batch. `s` may be passed later as another vector into the same
  query. Do not build a float-only MLP and bolt vision on afterwards.
  The label is the zone of allowance below (`neural_net/oracle.py`).

### Zone of allowance

`noop` when the target is within 70% of `agent_r`. That disc is also
the whole of the "inside the agent" training draw, so every one of
those targets is a noop. The outer 30% of the sprite is still a move
when a target from another draw lands there.

Otherwise `FORWARD` when the target lies in the 12° sweep of a beam
of half-width `0.6 * agent_r`, and the shorter turn outside it
(`CLOCK` when the target is clockwise of facing). The beam is the
strip within `0.6 * agent_r` of a facing ray. The zone is every such
strip whose facing is within 6° of the agent. The previous zone was
this same sweep of a beam one full radius wide.

![Zone of allowance, to scale](zone_of_allowance.svg)

The head stays four logits and a softmax. A two-output head is a
possible later change, and only if stun-lock is still there after
these labels. At a large distance the right move is hard to see, so a
scalar can still jump from one frame to the next; that is why it is
not the fix now. If it is tried: a halt sigmoid in (0, 1), noop below
0.5, otherwise an action value in (−1, 1) — below −0.5 ANTICLOCK,
above 0.5 CLOCK, and FORWARD in between. Being near CLOCK is then far
from ANTICLOCK inside one frame. Decode in one function, train the
action value only when the label is not noop, and keep scoring the
decoded move against the four labels.

The pool is a few hundred thousand parameters. The backbone is the
bulk. This is the Helix idea of a fast net with its own eyes (Figure,
"Helix", 20 Feb 2025: 80M S1, own conv backbone, 200 Hz, conditioned
by a stale S2 latent) cut down to four logits.

`neural_net/s1.py` keeps every ResNet-18 stage (stride 4, 8, 16, and
32 on a 768 frame) and pools each map with the target query. The four
pooled vectors are concatenated into the 4-way decision. ImageNet
weights are an initialization option only; after that the whole
module is a `state_dict`. `s` is not an input.

### Later option: one backbone, both nets

Not part of the first S1. When it is worth doing, run the
convolutional backbone once per frame. S1 reads the map every tick.
S2, on its slower turn, reads the cached map through a linear
projection into the 12B hidden size, spliced in where the image
soft-tokens sit.

Gemma will not understand those vectors on day one. Its pretrained
eye is the pairing of `embed_vision` with the existing weights. The
finetune has to make the new features necessary: drop the native
image tokens on a fraction of steps, so the loss can only be reduced
by reading the convolutional features.

Keep the other schedules available, including for tasks that should
still use Gemma's pretrained visual recognition:

- **Native tower only.** Convolutional features not fed to S2.
  `embed_vision` carries the image, as today.
- **Convolutional tower only.** Native image tokens dropped. S2 has
  to read the shared map.
- **Both disabled.** Text only, for a task that should not see a
  frame.
- **Both on**, with the native tokens dropped on a fraction of steps,
  is the mixture that teaches S2 to use the shared map without
  deleting the pretrained path.

Until that finetune holds, S2 keeps receiving ordinary pixels.

## 2. Which checkpoint

**Decision (his call): start from the aug27 weights** —
`aug27_big_step_iter1_step313`, or `aug27_big_step_iter2_step332`,
the later adapter in the same Sep 3 dump. Either is a LoRA on
Gemma 4 12B, not a new model. The bet: the adapter has learned more
latents about the board than the fresh base has, and the tics can be
edited out in SFT. The original recommendation here was the fresh
base; recorded as disagree-and-commit. The evidence below stays as
the caveat list the SFT has to plan for.

Counts below use non-empty replies only. iter1 and iter2
`traces.jsonl` are mostly pruned tombstones.

| Source | Player starts with `OBS:` | Player emits `[ANALYST]` / `RATING:` | Analyst emits `RATING:` | Analyst emits a literal `[ANALYST]` tag |
|---|---|---|---|---|
| July 24 play, bare `gemma-4-12B-it` | 199/206 (97%) | 0 | — | — |
| aug27 smoke1 (after iter1) | 248/263 (94%); `OBS:` appears in 263/263 | 0 | 262/262 | 122/262 (47%) |
| aug27 smoke2 (after iter2) | 270/293 (92%); `OBS:` in all 293 | 0 | 289/289 | 160/289 (55%) |
| Sep 10 control, aug18 | 337/339 (99%) | 0 | 338/338 | 131/338 (39%) |

The player does not pick up the analyst's `RATING` / `WRONG` /
`[ANALYST]` habit. What it does is a fixed script: `OBS: I am at …;
my eye points toward … o'clock`, then `REASON`, then one move token.
Replies that do not start with `OBS:` almost all start with
`[REMEMBER target: …]` and then the same `OBS:` line. Prompt B in the
September smoke pushed that REMEMBER-first opening to about 94% on
both aug18 and step313. Prompt C deleted `REASON` (0 of 397 step313
replies contain it). The template follows the prompt. The July base
already obeyed `OBS:` before this training.

The adapter's scar is the analyst voice and the vertical words. About
half of analyst replies insert `[ANALYST]` as a section marker, almost
all open with "The player's response is analyzed…", and `TARGET:` plus
`RATING:` are essentially mandatory. The grader agrees with the
flipped map. In `sep10_smoke_pC_aug27s313`, an analyst writes that
"I am at the bottom right" is correct for agent `(0.605, 0.814)`. In
this engine, larger `y` is higher on the screen. `0.814` is the top of
the board. The July base was still saying "upper-left" and
"lower-right".

Caveats that stand under the aug27 decision:

- **The tics differ in depth.** `[ANALYST]`, the mandatory `TARGET:` /
  `RATING:`, and the "The player's response is analyzed…" opening are
  surface habits; clean SFT data that never contains them should wear
  them away. The up/down swap is not a surface habit — the grader
  *agrees* with the flipped map — so it must be actively
  counter-trained, not just left unreinforced. The `s` head is a
  lever here: its regression labels carry the true y-up convention on
  every token.
- **The move-token policy is not a reason to keep these weights.** It
  is the adapter's main earned skill, and it migrates to S1; S2 stops
  emitting move tokens. Whatever value aug27 has must come from board
  latents, not from the policy.
- **The bet is cheaply testable.** Train the section-3 coordinate
  head with the trunk frozen, once on aug27 and once on the fresh
  base. If aug27 really carries more board information in its hidden
  states, the frozen-trunk probe shows it directly, before any SFT is
  spent.

The fresh base remains the fallback if the scars resist editing: it
keeps the bake-off reasoning, drops the `[ANALYST]` tic and the
trained up/down swap, and the same system prompt puts `OBS:` back
immediately.

**2026-11-28 addendum.** The surface tics did wear away; a deeper
scar did not, and it is not in the table above. `joint_v3_fable_E3`
(the joint-run lineage, through `localizer_finetuned_v1` on this
section's aug27 trunk) keeps base-level general reasoning —
LiveCodeBench v6, thinking off: 65/175 against 66/175 for the base —
but behaves as the player on any board-shaped input regardless of the
system prompt. In the failure-analyst role it believed the player's
flag, would not correct itself, and did not use the tools; raw Gemma
did the task under the same prompt. The picture selects the policy,
not the prompt. The next player finetune has to make the prompt
load-bearing: role- and task-varied data on the same boards, targets
in the model's own voice with oracle content spans, and a per-epoch
prompt-dependence gate. Plan and literature: `FUTURE_GOALS.md` goal 15.

## 3. How to emit `s`, `v`, `v_bar`

Add a second linear head on the same vector that feeds `lm_head` (the
last hidden state, hidden size 2304). Six outputs, about 14k
parameters. Train it with a regression loss. Leave the 262,144-way
softmax alone.

Hijacking six vocabulary rows fails because `tie_word_embeddings` is
true, so those rows are also token embeddings. Their pre-softmax
values are scaled to compete with a quarter-million other logits.
Masking them out of the softmax removes them from the word
distribution and does not turn them into coordinates. `v_bar` has to
be able to leave the square, so do not put a sigmoid on all six. An
unbounded linear head is the right constraint. A sigmoid only on `s`
is optional.

Call that head on every new token. The extra matmul is nothing next
to the tied 2304×262144 head. For the first training pass, put the
loss on `s` only, one `(x, y)` broadcast across the reply — valid
while the agent does not move during a reply; once S1 acts mid-reply,
labels pin to the frame S2 saw (section 4). Leave `v` and `v_bar` at
loss weight 0 until there are labels. An untrained head will still
produce numbers. Do not hand those to S1.

If a later run has to teach the look by reward instead of a labeled
point, keep it off the vocabulary. The game consumes the 6-vector at
each reply token, and S1 walks `(v + v_bar) / 2` during that token's
interval, so the scalar attaches to those actions. He does not want a
density over the coordinates. Re-forward the stored reply under the
current weights, regress the head toward a stored look only when that
interval's advantage was good, and drop the rest. A hidden state saved
before later batches stepped the model is not a graph to backward
through.

The better option, while the simulator is available: search for a
look, then distill it with the same L2. From a stored state and the
target the reply named, roll S1 (or the oracle) forward on a handful
of candidate points and keep the one that makes progress. Sample those
candidates near where the previous model already placed its look, plus
a few farther out, so the search spends its rollouts where the head is
already close. The winner is an ordinary regression label on the
re-forwarded reply. No density, no sampled policy, no ratio. The label
depends on the board and the named target, so a replay stays valid
after the weights move. Keep the search near the named target so the
look does not contradict the words.

## 4. S2 vision: stale frame at the end of the prompt

Initial approach: one frame per S2 turn, stale for the whole reply,
with the image tokens placed at the **end** of the prompt, right
before generation. KV caches invalidate from the changed token
onward, so everything before the image — system prompt, history —
stays cached across frame swaps; only the image and the reply so far
ever need recomputing. At 768×768 and 48-px patches the image is
16×16 = 256 tokens.

Optional later optimization: refresh the frame every N tokens
mid-reply. A refresh at reply position `t` is a prefill of
~`256 + t` tokens, so the FLOPs overhead is `(256 + t)/N` extra
token-forwards per emitted token. At N = 1 (every token, t̄ ≈ 100)
that is ~300× decode — out of the question. At N = 32 it is ~10× in
FLOPs, but wall clock is much kinder: decode is memory-bandwidth-bound
(the whole model streams per token) while a few-hundred-token prefill
is one compute-bound pass costing a handful of decode steps, so
N = 32 lands near ~10% wall-clock overhead. A refresh is an ordinary
prefill: torch >= 2.14 fixed the old 1-mod-32 SDPA bug, so do not
special-case that width.

Stale vision makes the emitted `s` stale too: the head reports the
agent position in the frame S2 saw, not the live engine state, and
the training labels must be pinned to the seen frame — a label from
the live position would ask the head to predict motion it cannot
observe. If `s` is ever an input to S1, handle the staleness
explicitly: S1 sees a fresh frame every tick, and a stale `s` must
not override it.

## 5. Gemma 4 as S2

Gemma 4 12B stays the S2. The bake-off picked it over the other open
vision-language models for analyst and debrief quality, and those
requirements have not changed. The encoder-free setup fits a
coordinate head: the hidden state that predicts the next word has
already attended to the raw patches.

The vocabulary is huge, so decode stays heavy no matter how small the
coordinate head is. Torch >= 2.14 fixed the old left-pad SDPA bug
(`transformers` #47651, residue 1 mod 32).
Qwen3-VL-8B was the closest alternative, and it lost that bake-off.
E4B is faster and has a real vision tower. It is a worse decider. Do
not change families to make the six floats easier.

## 6. Same repo

Stay in this repo. Put the new loop in `neural_net/` and call the engine,
the renderer, and the oracle from there. A new repo would mean
re-paying for the geometry and the Gemma loader.
The debt that hurts is writing this inside `interactive.py` and
`modes.py`, where every ask inherits `OBS:`, NAMS, and the analyst
round. Do not do that.

OBS: and the analyst round stay out of the S2 loop. NAMS tips do not:
the S2 system prompt is assembled from `core_s2_*` Preference rows, and
a saved tip is part of the next prompt. See `.cursor/rules/tips-are-the-prompt.mdc`.

## 7. Two constraints on the handoff

The loop in `neural_net/` updates S1's target on every new token: S1
steps on the live game until the next token's forward returns (or
until an optional step cap). An untrained `v` will send it after head
noise; that is what the head's training is for. Do not hand an
untrained head's numbers to a run you mean to keep.

`s` in the text and `s` in the head will diverge on purpose at first.
The word loss never touches the new head. The September analyst
already says "bottom" and then prints `y = 0.814` and marks itself
correct. The head is how that sentence stops being graded against
itself.

## 8. Shelved: isolated probe before the next head run (2026-09-29)

Written after the sep24 learn-to-look review. Shelved by his
decision: three improvised attempts come first; this is the fallback
if they do not move the coordinate loss below the baselines.

What the sep24 numbers say. Labels from `look_moves.jsonl` give a
constant-predictor MSE of 0.055 (`s`), 0.113 (`v`), 0.245 (`v_bar`),
0.138 overall, and a text-only lookup (phrase -> point, `s` = mean)
of 0.057 overall. Decomposing the logged loss
(`L2 ~ 2*loss - replay - CE`, replay ~0.15-0.20 with KD against an
identical anchor) puts the run's L2 at roughly 0.3-0.4 and never
below ~0.10. The head did not reach even the text-only floor. With
LoRA at 3e-6 for 5.8k steps the trunk moved ~0.017 per parameter in
Adam units, about 1/1400 of OpenVLA-OFT's recipe (5e-4, 50k steps),
so the run was a linear probe of frozen last-layer features fit by
SGD. Also 73% of `v` labels were corners, which need no vision.

The probe. The 46k images and prompts are on disk. Forward 4-8k of
them once with `output_hidden_states`. Cache the reply-position
vector at layers {8, 16, 24, 32, 40, 48} and the 256 image-token
states at two middle layers (fp16, ~2 MB per example per layer).
Then, on the cache:

- Closed-form ridge regression per layer for `s` and `v`. Read RMS in
  board units against the floors above. `s` is one green disc; if no
  layer recovers it linearly from 8k examples, the frozen-trunk route
  is closed.
- A small attention pool over the cached 16x16 token grid, keys with
  2D coordinate channels, query from the reply-token vector, soft
  argmax to a point (`S1._pool` on Gemma's tokens). Minutes to fit.
- Optionally an MLP on the best single layer, to see if depth in the
  head buys anything once the layer is right.

Literature behind the layer choice: intermediate layers beat the
final layer on probes (Skean et al., ICML 2025, arXiv:2502.02013);
last-token probes on MLLMs drop sharply at the topmost layer
(arXiv:2402.17304); GR00T N1 reads layer 12 of 24 and found it beat
the final layer (arXiv:2503.14734); SmolVLA attends to the first L/2
layers (arXiv:2506.01844). The final layer works when the trunk is
trained for it (OpenVLA-OFT, arXiv:2502.19645, MLP on final states,
L1 loss, LoRA lr 5e-4).

What the probe decides. Which layer the head reads, and whether it
reads one vector or the token grid. After that, a training run with
the trunk unfrozen for real (LoRA lr in the 1e-4 to 5e-4 range, KD
anchor on), `l2_v` split by candidate kind, and the two floors
printed at startup so the RMS lines have something to be read
against. More frames only after the loss moves under the floors.

## 9. Localizer (2026-09-30)

The sep24 linear head read the final hidden state. That state is the
next-token distribution, and the run never moved the trunk enough to
make it a vision feature. The Localizer reads one earlier decoder
layer instead, and it is the only thing that trains.

Readout. Gemma 4 12B has 48 decoder layers. `KEPT_LAYER = 24`. The
image is the 16x16 of patch tokens at that layer's output (256
states, not the 257th soft token). A query comes from the same layer
at the reply positions of the token being scored. Both are projected
to d = 512. Two pre-norm self-attention layers refine the grid. Three
heads (`s`, `v`, `v_bar`) attend it. The point is the
attention-weighted cell centre plus a zero-initialised offset, so step
0 is the softmax expectation. Cell centres match `S1._pool`: row 0 is
the top of the board, world `y = 1`.

Not built, recorded here so it is not reinvented: a softmax mix of
layers `(16, 24, 32)` with a learned per-head temperature, one buffer
of about 1500 images, and the choice rule "keep the shallowest layer
that reaches the text-only floor". Tonight is one layer. `--kept-layer`
changes it.

Base model. `aug27_big_step_iter1_step313`. Its `embed_vision` was
trained on board frames. The sep24 LoRA is discarded: at 3e-6 for
5806 steps it moved about 1/1400 of a real VLA fine-tune, so it is not
a vision adapter worth keeping. The trunk stays frozen. No LoRA
gradient, no replay, no KD, no token loss.

No image. Every coordinate is 0.5. Not NaN, not zeros. A prompt with
no picture still has to hand `_split_coords` six ordinary floats.

Loop. Stage A is the shared stem (system, notepad, history, picture,
through `Question / instruction:`), one forward per image, stopped at
the kept layer. Stage B is that image's K questions, teacher-forced,
reading the repeated stage-A cache. K questions per image is exact:
the question is after the picture, so the cache does not depend on it.
Several images per prompt would not be exact, and a cached query from
image A is never paired with a grid from image B. `--single-stage`
recomputes the picture for every question when the two-stage check
fails. The check is a relative error under 0.05 on the first image's
first question, query and grid, two-stage against a full forward.

Floors, from labels only. Constant: RMS of predicting the running
mean, per pair. Text-only: `s` is the running mean of `s`, `v` is the
running mean of that phrase, `v_bar` is `2 * mean_s - v` on a look and
`v` on a move. The log line prints the model's RMS next to both.

CoordEmbedder. Built, installed on the token embedding, gate exactly
0, `enabled` False, not in the optimizer. Inputs are `v` and `v_bar`
only (`s` is in the picture). Anything outside `[-1, 2]` raises; there
is no clamp. The map is `(x + 1) / 3`, which sends that interval onto
`[0, 1]`. Eight fixed Fourier bands. Band 0 is `cos(pi * x_unit)` on
`[0, pi]`, strictly monotone, so the lowest band alone is injective.
The projection is `Linear(32 -> 3840)` with std-0.02, not zero: the
output is `tanh(gate) * proj(features)`, and a zero projection plus a
zero gate is a saddle (both gradients are zero). `tanh` rather than
`sigmoid` (0.5 at init) or `ReLU` (no gradient at 0). RoPE is not an
additive sine in the residual, so these bands are not a second
positional code. Shelved ablation: bilinear lookup in
`embed_vision.pos_embedding` instead of the Fourier path for `v`.

Phase order. This trainer is learn to look: frozen trunk, Localizer
only. Learn to tell where you are looking comes after a Localizer hits
the floors. That later phase sets `enabled`, teacher-forces label `v`
and `v_bar` at reply positions, later mixes in the Localizer's own
detached predictions, adds a read-back loss (a later position must
reproduce an earlier injected coordinate), and trains LoRA at 1e-4 to
5e-4 with the KD anchor on. The gate does not move before that.
