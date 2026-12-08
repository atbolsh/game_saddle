# Future Goals

This file tracks work that is intentionally out of scope for the current
milestone (the Gemma 4 E4B + NAMS game agent) but is a real objective for
later. Items are not commitments; they are reminders. The README's
"Notes / limitations" section points here.

Status legend: **Not started** / **Exploring** / **In progress** / **On ice**.

## 1. Automatic finetuning dataset generation — *Not started*

Combine mode 1 (game-playing traces, with the game image as context) and
mode 3 (self-evaluation verdicts over Conversations + Reasoning traces,
with the Settings dict available) to produce supervised-finetuning
datasets for Gemma 4 E4B. Each training example will be assembled from the
recorded `(:Message)-[:CAPTURED_STATE]->(:GameSnapshot)` pairs and the
linked reasoning traces, with the mode-3 verdict used as a quality
signal / label filter.

Concrete first steps when picked up:

* a Cypher export that, for a given session, returns the ordered
  `(before_image_path, question, action, gold_collected, verdict)` tuples;
* a `dataset.py` builder that materialises these into HF `datasets` rows
  (image + text instruction + target action);
* a quality filter that drops turns the mode-3 evaluator scored below a
  threshold.

## 2. Interior walls and multi-gold levels — *Exploring*

Generalise the level generator past `random_bare_settings` (4 boundary
walls + 1 gold piece). Targets:

* `discreteGame.random_settings(...)` with `num_extra_walls > 0`,
* multiple gold pieces (`typical_max_gold_num > 1`),
* the angle-restricted variant (`restrict_angles=True`) for cleaner
  autoencoder pretraining.

This requires the agent to handle obstacles (wall-avoidance) and
sequential gold collection. The `ACTION_MAP` and per-move recording
machinery in `agent/game_io.py` and `agent/modes.py` already generalise;
only interior walls (and an engine-native walk-out terminal) remain.

**2026-08-12 notebook-only cut:** `agent/game_io.new_multi_gold_game` +
`boundary_openings` (non-AI oracle of boundary gaps) +
`MultiGoldSelfEvalSession` exercises
0–3 golds, sealed vs open rooms, target commitment (`TARGET:` line),
walking out an opening, and `[END_GAME]` when the room is sealed and
empty. **2026-08-25:** training datagen uses that factory (`--multi-gold`);
weekend smoke stays sealed one-gold. See goal 10.
**2026-12-08:** `agent/game_io.py` (`num_extra_walls`, rotated-wall
`boundary_openings`) and `notebooks/play.ipynb` (`WALL` toggle) now support
one interior wall, and Family H (`neural_net/mark_wall.py`) trains
Localizer `[MARK]` waypoints around a blocking interior wall via pure RL
(see goal 16).

## 3. Audio and video modalities of Gemma 4 — *Exploring*

**Measurement harness written (2026-08-12), first run pending.**
`training/eval_av.py` scores a named checkpoint against the frozen
Gemma 4 12B base on LibriSpeech test-clean (WER) and NExT-QA multiple
choice (letter accuracy), using the standard processor chat-template
parts `{"type": "audio", "path": ...}` / `{"type": "video", "path": ...}`
(video via `num_frames` / `do_sample_frames`). Whether the 12B accepts
both modalities through this path is settled by the script's first
remote run — a processor rejection there is a finding, not something to
route around.

Still future work:

* feed short audio instructions (e.g. a spoken "turn right") to the agent
  in mode 1, and record the audio as a message attachment;
* feed a video roll of the game (a sequence of frames) instead of a
  single still, and let the agent reason about motion;
* record those modalities into NAMS as `GameSnapshot`-style media nodes
  (audio/video bytes on disk, path + small preview on the node, mirroring
  the image-storage approach in `agent/image_store.py`);
* enable the video/audio KD **replay** placeholders in
  `training/datasets.json` — independent of all of the above (replay needs
  no game-harness connection). Deliberately sidelined for the first
  training rounds: the vision/audio towers are LoRA-frozen, so drift risk
  is low, and enabling costs converters + a fresh VRAM profile (rationale
  in `training/TRAINING_EXTRA_DATASETS.md`). The eval script does not
  unblock that.

Currently only image + text are used **in the agent loop**; audio/video
comprehension is measurable off to the side.

## 4. Analyst revamp: CORRECT spans + per-span ratings — *Not started*

Today the analyst emits one message-level `RATING:` plus verbatim `WRONG:`
span quotes; the reward mapping (`training/game_traces.py`) turns that into
per-token weights. The revamp would make the signal denser and more
surgical:

* a `CORRECT:` span mark beside `WRONG:` (praise specific reasoning, not
  just flag mistakes);
* per-span ratings instead of (or refining) the single message-level
  rating;
* an **arousal / novelty axis** beside quality (see goal 5): the analyst
  rates "how surprising or consequential was this moment?" separately
  from "was this a good move?", so a locally-sensible step inside an
  endless loop stops earning full marks. The 2026-08-04 retest showed
  exactly this failure: each individual "rotate toward the gold" move
  looked reasonable to a per-move rater, so a spin-loop was rated +1.0
  move after move.

Deferred as a multi-day project (new analyst prompt, new parser, new
verification harness, new weight mapping, regenerated data). **Trigger to
pick it up:** perception/move quality stalls across training iterations
while analyst ratings stay high — the signature of the message-level
rating being too blunt (see the reward-scheme section of
`training/TRAINING_GAME_TRACES.md`).

## 5. Novelty / arousal reward shaping — *Exploring*

A first, deliberately crude cut ships in `training/game_traces.py`
(`NoveltyTracker`, marked WORK IN PROGRESS): the k-th consecutive
identical move keeps only `0.9^k` of its cloning weight (floored at 0.1,
"unrewarded" rather than "unlearned"), so a repeated-move loop stops
feeding on itself. Its companion `ACTION_BALANCE` (per-action
inverse-frequency reweighting) is an explicitly TEMPORARY hack
(screaming comments in situ) and is NOT part of this goal — it must be
removed, not refined.

The biological framing worth building toward: animals carry a general
**arousal** mechanism — vagus-nerve-mediated fear responses, and the
analogous surge after large positive rewards — that sharpens learning for
whatever happened *shortly before* a highly surprising, threatening, or
rewarding event. A survived near-miss or a big find is consolidated far
more thoroughly than a routine step; conversely, "boredom" keeps us from
getting excited about every step we take. Both directions belong in the
loop, not just the decay:

* **positive arousal**: upweight the moves leading into gold pickups,
  wins, and narrow escapes (the win boost in `example_scale` is a
  primitive version of this — it could become event-triggered and
  magnitude-scaled);
* **state-aware repeat detection**: the current tracker only catches
  identical *consecutive* moves; alternating CLOCK/ANTICLOCK oscillation
  or a revisited `(position, heading)` sails through — hash the state,
  not just the last action;
* **per-game action-entropy bonuses** as a softer alternative to streak
  decay;
* **data-sampling side**: rather than (only) reweighting after the fact,
  datagen-time rejection sampling / deduplication of low-novelty records
  shapes what enters the corpus at all — a natural companion to the
  analyst revamp's arousal axis (goal 4), which would let the rater judge
  novelty from inside the trace;
* **rare-move rewards**: a graded, novelty-integrated bonus for actions
  underrepresented in the current corpus — the principled successor to
  the blunt equal-mass `ACTION_BALANCE` reweighting, which assumes all
  move types deserve identical total mass and cannot survive into
  environments where they genuinely differ in importance.

**2026-08-11 finding (aug6 11-epoch run): the residual failure is
TRANSITIONS, and it is measurable.** The move-repetition attractor
survived the reward rework in a milder form: within-game turn direction
is 97% self-continuing by the late epochs (flip rate fell 0.10 → 0.03
across the run — training *deepened* the commitment; p90 same-direction
runs of ~40 turns = full orbits), FORWARD runs are 83% self-continuing
with ~90% of aborts geometrically justified, and both continuation
behaviors are locally right. What the model gets wrong is *when to
switch*: given a ray-hit (oracle says FORWARD), it starts walking only
~50% of the time, spinning straight past the alignment it just earned —
the single biggest leak between its ~10% win rate and actually winning.
Those decisive transition moves are a handful per game, drowned in
~2,600 correct-continuation moves per corpus. Concrete next cut:
**up-weight transition moves** (first FORWARD of a run on a ray-hit
round, first turn after aim is lost — the oracle meta already labels
both) via `example_scale`, and switch the novelty decay ON so the k-th
consecutive identical turn stops earning full cloning weight. This slots
under the existing arousal framing: a transition IS the surprising,
consequential moment worth consolidating.

## 6. Trust region as a CONSTRAINT: additive per-token KL — *Not started*

Today the trust region is a *dataset*: `PlayerAnchorSource` replays player
traces at weight 0.25 with `loss="kd_anchor"` (teacher = the parent
checkpoint). That bounds drift only as strongly as its share of the
gradient mass — it competes with the task loss instead of constraining it.
The industry-standard form is an **additive per-token KL penalty computed
on the same batch**:

    loss = task_loss + lambda * KL(student || parent)

evaluated on the game batch's own tokens via the existing
`_base_model_logits(teacher="anchor")` machinery — no extra data pass, and
the anchor becomes a constraint on *every* update. Start at
`lambda ≈ 0.05–0.1`, or use an adaptive controller targeting a KL budget
(trl's adaptive KL targets a few nats per response). Two cautions,
recorded when this was deferred (2026-08-05): the CARE-style result that
KL anchors can *backfire* by pinning the model to whatever the parent
already does (checkpoint selection — already in place — is the
complementary defense), and lambda interacts with the LR (retune after
the 3e-6 drop, not before).

## 7. GRPO / group-relative on-policy RL — *Not started*

The current trainer is single-sample offline REINFORCE: one graded reply
per position, weights = shaped advantage, no importance correction, one
epoch per batch. The natural upgrade once the loop is stable is
**GRPO-style group sampling**: generate K replies per position, compute
advantages *relative to the group* (no learned critic needed — the group
mean is the baseline), and update with ratio clipping. What it buys here:

* the group baseline solves analyst saturation *structurally* — even if
  every reply gets 0.9+, the within-group ranking still carries signal
  (the exp-advantage-vs-corpus-mean mapping in `game_traces.py` is the
  poor man's version of exactly this);
* on-policy sampling kills the off-policy staleness caveat entirely;
* published Gemma-family recipes exist to copy (Google Tunix GRPO at
  lr 3e-6 — the same scale the trainer now uses).

Cost: K× the datagen per position and a harness rework (the dispatcher
already batches, but the trace format assumes one reply per round).
Prerequisite: a reward cheaper than the full analyst call per sample, or
K analyst calls accepted as the price.

**2026-12-08 note:** On-policy group RL (PPO/GRPO + pure-RL winner CE over
`M=8` × `K=64` draws) is now proven on the **Localizer** coordinate head
with a frozen trunk (`neural_net/mark_wall.py`, `mark_wall_v3` reaching
`78.1%` held-out win rate; see goal 16). Full trunk-level text-reply GRPO
remains not started.

## 8. NAMS entity-extraction pollution — *Done* (2026-08-25)

**2026-08-13 finding (July session dumps + aug11/aug12 reset censuses):**
NAMS ran spaCy NER over every message, and spaCy on geometry/clock-face
prose produced steady junk entities: `~118 degrees` as a Person, `CLOCK` /
`CLOCKWISE` / `~4:20` as Organizations, `\approx` / `OBS` / `AI` as
Geopolitical Locations, `radians` as an Organization+Group, LaTeX sliced
mid-expression (`\text{atan2}(-0.0204` as an Organization), clock-position
phrases (`4:18 o'clock`) as Event+Time. Volume: ~6,000 junk entities per
60-game datagen epoch (~3.5–4k `Entity+Object`, ~1.9k `Entity+Event+Time`,
~130 Person / ~150 Organization / ~110 Location), roughly 2 per
generation. Character: almost all were single-mention orphans (~1
`MENTIONS` edge each — unique numeric strings, not shared references),
and where strings DID repeat, resolution failed to merge case/label
variants (4 `agent` nodes shadowing the seeded semantic `Agent`; `OBS`
under two label sets). Everything sat at spaCy's default ~0.85
confidence, so thresholding was not a lever.

**Done:** `make_memory_settings` sets `extractor_type=ExtractorType.NONE`
(and `enable_llm_fallback=False`). Messages are stored without auto-NER;
the long-term graph is the five seeded entities plus Preference rows.
spaCy/GLiNER weights still download via `scripts/setup_env.sh` so a later
re-enable does not stall mid-run. `reset_memory_to_seed` still purges
leftover extracted `Entity` nodes from older graphs.

Do not turn extraction back on as the discovery path for novel in-game
objects — that is goal 12. Reasoning traces are unchanged.

## 9. Debrief notepad injection — *Not started*

`_BLOCK_REVIEW_WHOLE_REPLY` (shared by the scene analyst and debrief) now
tells the reviewer to check `[REMEMBER ...]` lines against "the notepad
shown in your context". `build_scene_analyst_messages` injects that
notepad; `build_debrief_messages` does not. In debrief the instruction
is therefore dangling. Harmless today (debrief reviews recorded play,
not live `[REMEMBER]` spam), but if debrief verdicts ever complain
about a missing notepad, either inject the recorded notepad into the
debrief builder or gate that one sentence out of the debrief
composition.

## 10. Align training with multi-gold / target-exit play — *In progress*

The 2026-08-19 mode unification put target commitment, openings, and
`[END_GAME]` into every player/analyst prompt. **2026-08-25 training
datagen cut:** `run_weekend` datagen passes `--multi-gold`
(`MultiGoldSelfEvalSession`, `n_gold=None` → uniform {0,1,2,3},
`opening="any"`, `end_on_clear=False`). Eating gold does not end the
game. A win is a correct `[END_GAME]` on a sealed empty board, or walking
out so the agent disc contacts the unit-square boundary with no gold
remaining (`discreteGame.agent_exited`; datagen queries it after
`end_round()`). The oracle aims at remaining gold, then at opening
centers, then `END_GAME`, using the engine-validated `TARGET:` line;
`oracle_verdict` grades a quit as correct/wrong instead of unknown.
Analyst prompts already include the `openings` dict entry; player context
still strips it.

Weekend **smoke** is unchanged: sealed one-gold, eat-gold win, so those
win rates stay comparable to earlier runs. t5/t8/t9 stay on that default
too.

Still open:

* action-balance still pins `[END_GAME]` at 1.0 (inverse-frequency would
  amplify a handful of quits);
* walk-out is `discreteGame.agent_exited` (disc contact with the
  unit-square boundary; sealed rooms cannot fire it because boundary
  walls are thicker than `agent_r`);
* drop the player-facing "END_GAME is not available in this mode" notice
  on the sealed smoke path (still correct there).

## 11. Agent-written core tips (the "always after" plan) — *In progress*

S2 play writes with `add_s2_tip`: a `[TIP: one line]` in a reply is
stored as `core_s2_5NN_<slug>`, and `assemble_s2_prompt` puts those rows
after the seed. The play notebook can edit and delete them. The failure
analyst's `[NOTE]` is a scratchpad on that conversation, not a tip. The
analyst tip-writing tool is still the remaining work.

A future tool will let the player and the analyst write their own core
tips into the same substrate the system prompts load from
(`core_player_*` / `core_analyst_*` Preference rows, assembled by
category-sort). The TOOL, never the agent, assigns the category name:
role prefix (`core_player_` / `core_analyst_`) + a number in the reserved
500+ range + a short slug. Because assembly is category-sort, agent-
written tips therefore always land AFTER every seeded block (seeded
numbers stop at 140; t1 enforces < 500), in a deterministic, reproducible
position, with zero code changes. Landing before the seeded blocks
(numbers below 010) is deliberately possible under the same sort
mechanism but not the default.

Analyst-authored tips get `tag_analyst_text` applied by the tool, so both
gates (category prefix and `[ANALYST]` text scrub) hold; player-authored
tips stay untagged.

`get_core_tips` already keeps well-formed extras in the 500+ range.
The S2 writing tool is `add_s2_tip`. The analyst writing tool is the
remaining work.

Trigger to pick it up: player-written `tip_learned_*` tips seeing real
use (2026-08-19 discussion).

## 12. Deliberate agent-saved memory — *Not started*

Auto-NER is off (goal 8). The session notepad (`[REMEMBER key: …]`) is
session-scoped, exact-keyed, and unembedded — it never enters
`get_context` similarity recall. Future tasks will introduce unseen
in-game objects; the player must be able to **commit** a fact to
preserve it, and those writes should be gradeable and schedulable into
training.

Do not turn spaCy/GLiNER extraction back on as the discovery path.
Novel objects appear on the **frame** first; NAMS extraction only reads
**message text**, and a malleable GLiNER schema only lists *kinds*, not
instances. The house pattern is already `[REMEMBER target:]`: a
parseable token in the reply, the harness writes an exact row, the
analyst grades it against Settings.

When picked up:

* a parseable write token in the same family as `[REMEMBER]` (the
  **tool**, not the model, assigns the graph key — same rule as goal 11
  for tips);
* persist via `long_term.add_entity` when the fact should survive
  sessions and be `[SEARCH]`-able; keep `SessionNote` for this-game
  scratchpad. Preferences stay tips, not objects;
* type catalog stays code-seeded (new *kinds* are a seed/schema edit);
  new *instances* are saves;
* training is the REMEMBER path: the write is in the reply, the analyst
  has Settings/oracle, WRONG/RATING on the span, traces become the
  rows. Unverified NER nodes must not become CE/KD data.

## 13. Train VRAM / wall-clock, and context distillation — *Exploring*

The 2026-08-27/28 weekends showed the current recipe is **unsupportable**
as a default: counted-turn datagen at `--parallel 6` ran ~63 gens/h
(~47 h for 3000 gens vs the old ~8–12 h at p8 / shorter prompts).
Train1 at `max_example_chars=32000` lived (10.2 h, no rollback) but sat
at **p50 87.3 / max 90.0 GiB** of 95 — ~35 GiB and several hours above
the 16k-cap aug21 trains (~50 GiB, ~3 h) because OpenThoughts KD
materializes `[tail × 262k vocab]` fp32 several times. Do not raise the
char cap until the KD path is cheaper. Next launch should cut **prompt
tokens** and/or **long-target KD cost**, not add GPUs (DDP does not
split a batch-1 logit tensor; 2×32 GiB cards are worse).

### Train optimization (keep reply-only)

We already put loss on the **assistant reply**, not the prompt
(`weights` are 0 on the chat prefix). That is correct — do not start
training the board dump. What is expensive is **how** the reply is
scored when it is long:

* **CE (game, gsm8k, …):** a fused / cut-cross-entropy kernel that never
  builds `[T × V]` logits. Game tails are short; this is a win, not the
  OOM.
* **KD (OpenThoughts, analyst, SlimOrca):** soft CE needs the **full
  262k distribution** at every target position. `logits_to_keep` only
  helps when the target is a short tail; OT's target *is* the sequence.
  Chunk the KL (e.g. 2k positions) so teacher_probs / student /
  `log_softmax` never coexist as three 12 GiB matrices. The 2026-08-27
  crash was the third matrix (`log_softmax`) after step-0 eval, 12.3 GiB
  requested / 11.1 free.
* **`del` the `ModelOutput` wrapper** after taking `.logits` (unused
  hidden states / past KV). Do **not** `del` tensors still in the
  autograd graph — that is the "leaf already freed" class of bug.
  `del out` does not free student logits until backward.
* **Length fences in token space** (`input_ids.shape[1]`), not chars.
  32k chars dropped the worst OT rows and 67 long analyst rows; a dense
  12.5k-token row under 32k chars can still OOM. Encode first.
* Leave QLoRA + 8-bit Adam + `micro_batch_cap=1` on OT; those already
  shrank weights. The leftover is lm_head × long reply.

### Context distillation (keep behavior, drop bulk)

This is the same item that used to be called **prompt swallowing** —
behavior stays, bulk context goes. The harness is in
`training/context_distill.py` + `scripts/distill_prep.py`: rewrite traces
to a shorter player prompt, then per-epoch hard-CE clone (player +
analyst traces, plus the analyst KD leash), analyst gate, and sealed
smoke. First labeled run: `sep12_frankenstein` from
`aug27_big_step_iter1_step313`. Crash forensics for those long jobs
(parent file log, teed child logs, `.exit.json`, VRAM jsonl,
`heartbeat.json` / `last_step.json` / `crash.txt`) live in
`training/train.py` and `.cursor/rules/long-running-logs.mdc`. The cosine
step estimate now respects `batch_cap` and clamps leftover steps at the
LR floor.

**On ice (2026-09-15).** Uniform CE on rewritten old-prompt games did
not transfer the live policy: holdout CE fell, smoke win rate and
on-ray FORWARD did not. Prompt C / C′ cuts are parked on
`origin/prompt-b-core-verbatim`, `origin/prompt-c-procedure`, and
`origin/prompt-c-distill` — they are **not** on master. Next time we
touch this, change **one** thing at a time (recipe, or rewrite, or
prompt, or checkpoint) and verify gate / smoke / held-out before the
next knob. Do not stack a prompt rewrite on top of a first distill
run again.

Datagen time is dominated by **prefill T** (analyst contexts ~8k tokens)
and 50-round games, not by “the model is thinking harder.” Context
distillation means the **protocol stays** (move tokens, REMEMBER, ratings)
while the **repeated prose** shrinks — tips, NAMS dumps, and board text the
adapter has already internalized.

* Compose from the existing `_BLOCK_*` constants; do not fork copies
  (prompt-composition rule). Prefer dropping or compressing a block
  over adding a new mode.
* Do **not** stuff extra policy into `board_update_line` (mechanical
  update only). Tip / system-block edits are the place for “re-remember
  after eat” if that rate ever turns real.
* Measure success in **tokens** (`apply_chat_template` →
  `input_ids.shape[1]`), including image soft tokens. Character count
  and `chars // 32` buckets do not predict T or VRAM.
* A shorter prompt that changes move-token or grading behavior is a
  failed distillation. Check drama rates (`training/test_drama.py`) and
  `oracle verdicts` after a cut, not just gens/hour.
* Parallel: T²-ish prefill. Counted-turn prompts already forced p8 → p6
  on 96 GiB. Distill first, then re-measure parallel; do not guess T
  from char length.

### Additional experiments for distillation efficiency

The first distill recipe reused the weekend RL pair (`lr=1e-5`,
`max_grad_norm=0.1`). Distill is uniform hard CE (`example_weight=1.0`,
no span weights, no unlikelihood). The 0.1 clip exists so a noisy
**reward** batch cannot spike an update (2026-08-05; was 1.0). That
path is not in this mix.

On `sep12_frankenstein` the logged `grad_norm` sat at **15–35** every
step — clip-saturated. `clip_grad_norm_` records the unclipped global
L2, then scales the update to 0.1. Two-digit values are expected under
a 0.1 cap (~181M LoRA params, RMS ~0.002); they are not a blow-up.
Raising the cap to 1.0 at the same `1e-5` is ~**10×** the current
update, not “switch to the SFT default.”

When this is picked up again, ablate one pair at a time:

* weekend pair: `3e-6` + clip 0.1
* hard-CE pair: clip **1.0** with a still-low LR (`3e-6` or `1e-5`)
* do **not** return to `1e-4` (aug4 drift)

Score by held-out CE, analyst gate, and smoke / drama / gens-per-hour —
not by whether pre-clip L2 looks small.

### Stale semantic seed prefs (not the scene prompt)

The system prompt **is** loaded from NAMS. `load_scene_prompts` reads
the `core_player_*` / `core_analyst_*` Preference rows; `ensure_core_tips`
heals those from the `_BLOCK_*` constants in `agent/modes.py`. That path
**was** rewritten for counted turns. Updating `modes.py` and reseeding is
how the standing instructions change.

A **second** Preference catalog lives in `_SEMANTIC_MODEL_PREFERENCES`
in `agent/memory.py`: short rows named `controls`, `geometry`, `goal`,
`tip_distance`, `tip_facing`, and so on. Same node type, different job.
They are not assembled into the scene system prompt. They exist for
mid-game similarity recall (`get_context`) and for the full dump
`get_semantic_model` builds for privileged modes. `reset_memory_to_seed`
does not drop them as leftovers of an old graph — it **re-writes** them
from that constant. So after every run-start reset they come back as
whatever `memory.py` still says.

What it still says is leftover 1-step teaching. `controls` describes
CLOCK / ANTICLOCK as one `pi/30` step each, with no `[CLOCK n]`. `goal`
still describes eat-to-win one-gold. If `get_context` retrieves
`controls` into a player turn, the model sees one-step language **under**
a counted-turn system prompt. Privileged dumps include the row every
time. That is inconsistency in memory, not a second un-updated copy of
`modes.py`.

When distilling context into a shorter prompt, rewrite those seed strings
to match the current protocol (or delete `controls` if `_BLOCK_MOVE_TOKENS`
already covers it). Healing `core_*` from `modes.py` does not touch this
list. Do not treat "prompts updated" as "every Preference in the graph is
current."

## 14. Synthetic-situation training for analyst and player — *On ice*

**On ice (2026-09-16).** Not the current project. The recipe is written
down so it is not lost; do not pick it up while memory / play-and-reflect
is the live work.

Both halves share one idea: stop waiting for full games to produce the
failures you want to train on. Build the situations, then train.

### Analyst: constructed player text → multi-sample traces → CE or GRPO

Each item is a **new** situation (do not freeze a handful of planted
templates and replay them). The "Player" reply is not sampled from the
live policy first — it is **constructed**, with regex filters, into
known buckets: correct, partially correct, or false. That constructed
reply is the analyst's input. Run **multiple** analyst traces on that
same item. Then train on the resulting batches with either:

* **CE** on the traces that pass a programmatic check (verified
  `WRONG:` spans, sign-correct rating, format), or
* **GRPO** across the group, with a verifiable composite reward — not
  "rating equals `oracle_verdict`," which collapses the analyst into a
  slower oracle that never reads the reasoning.

`training/planted_errors.py` is the existing corruption half of this
(clock-word shift, direction swap, move-token scramble). The new work
is the situation factory, the balanced correct / partial / false
buckets, the multi-trace batch, and the CE/GRPO trainer. Starting
analyst backprop means the current KD-to-base pin
(`AnalystTraceSource`) has to become a parent-checkpoint trust region;
otherwise the leash fights the update. Shared-trunk: player smoke still
has to pass after an analyst-training run.

Related: goal 4 (denser analyst marks), goal 7 (GRPO machinery),
`training/TRAINING_TRACE_EXTRAS.md` (planted-error probe),
`training/TRAINING_GAME_TRACES.md` (engine-verified analyst STaR).

### Player: artificial trouble-area scenes instead of full games

Same factory, other role. Feed the **player** constructed scenes
instead of 50-round games, concentrated on known leaks (the
ray-hit → no-FORWARD transition in goal 5 is the standing example),
and train on the feedback of those. Full-game datagen drowns the rare
decisive turns in correct continuations; a scene factory can oversample
the failures.

The two halves can share a situation factory. They do not have to ship
in the same week.

## 15. Role-conditional finetuning: the board must not imply the player — *Exploring*

**2026-11-28 finding.** The `joint_v3_fable_E3` trunk (LoRA on Gemma 4
12B-it from the weekend families A–G plus the 10% manifest anchor) was
put in the failure-analyst role over the flagged memories. It took the
player's flag at face value ("the player said it stopped short, so it
stopped short"), would not correct itself, barely used the analyst
tools, and needed a long session of pointed questions to reach the
diagnosis: the `v` read at the final `]` sometimes jumped before a
move, S1 went the wrong way, and every such miss was flagged "stopped
short" whatever had happened. Raw `gemma-4-12B-it` under the same weak
analyst prompt loaded several memories, compared Settings and gazes,
and wrote a per-memory diagnosis.

The same day `training/lcb_compare.py` (branch `testing-llm-options`)
scored both trunks on LiveCodeBench v6 (175 problems from 2025
contests, thinking off, greedy, 1024 new tokens, public and private
tests): base 66/175, finetune 65/175; easy/medium/hard 42/19/5 against
40/20/5; eight problems only the base solved, seven only the finetune.
General reasoning is intact. HumanEval was tried first and is
saturated (90%+) under this harness; do not use it as a drift meter.

**Reading.** Not fried reasoning. The adapter is a conditional policy
whose trigger is the picture, the unit-square vocabulary, the Settings
JSON, and the bracket protocol — everything the analyst task also has —
rather than the system prompt. A LoRA delta is input-dependent: large on
inputs in the span of the training inputs, near zero elsewhere, and the
KD anchors pinned the far-away region on purpose. What the player data
taught, and therefore what fired in the analyst role:

* every target is short, declarative, and ends the message after the
  protocol line — so the analyst is hesitant and hands the turn back;
* the fabricated context (Recent block, notepad, Board update, saved
  tips) is true 100% of the time — so deference to the transcript is
  the learned rule; sycophancy by construction, stronger than the
  RLHF kind;
* "stopped short" is the stock flag example in `_BLOCK_S2_FAILURE` and
  one of the `_S2_FAKE_TIPS` — so the player writes it for every miss,
  and the trained analyst reads it as a familiar token sequence, not a
  claim to test against Settings;
* brackets belong to `[MOVE]` / `[REMEMBER]` / `[FLAG]` — so the
  analyst's `[LOAD n]` / `[GAZE n]` are avoided or misfire;
* CE on templated targets collapsed entropy on game-shaped inputs — so
  greedy decoding reads as certainty.

Lineage: the joint runs start from `localizer_finetuned_v1`, which
sits on the aug27 adapter (section 2 of
`s1_s2_design_notes/cursor-recommendations.md`). Each round anchored
far inputs; none protected "Gemma on a board under a non-player
prompt". The per-epoch analyst gate passed E3, so it measured something
else. The S2 joint trainer has no in-domain anchor at all
(`neural_net/s2_weekend_train.py` loads only the manifest).

Literature that predicts this pattern rather than a general drop:
Kotha, Springer, Raghunathan, ICLR 2024 (arXiv:2309.10105) — forgetting
as a shift in implicit task inference on inputs near the finetuning
data, recoverable by moving the input away ("conjugate prompting");
Biderman et al., TMLR 2024 (arXiv:2405.09673) — LoRA forgets in
proportion to what it learns; Betley et al. 2025 (arXiv:2502.17424) and
the OpenAI persona-features follow-up — a narrow finetune moves a
persona across a broad input region; Zhou et al. 2023 (LIMA) — SFT
mostly teaches format; Sharma et al. 2023 — sycophancy from
agreement-rewarding data; Askell et al. 2021 — context distillation: a
prompt trained under long enough stops being load-bearing; Agent-FLAN
and FireAct — tool formats survive SFT only when rehearsed.

**Chosen direction (his call, 2026-11-28): vary the role and the task on
the same boards, and use the model's own voice as the template.** Not
a sweep, not a clean analyst, not another finetune straight away; the
platform goes to learn-to-learn tasks first. When the player is next
trained:

1. **Self-template with oracle spans.** Generate the reply with the
   frozen base (adapter disabled) under the player prompt; keep its
   phrasing and structure; substitute the engine's facts into the
   content spans (hour, direction, target name, look/move line, flag
   text); CE on those spans, low-weight CE or KD on the rest. Yang et
   al., ACL 2024 (arXiv:2402.13669) is the measured version of this.
   Not raw self-outputs: base vision on these boards is unreliable,
   and families A/B/G exist to teach the trunk to read the injected
   code, so their content spans must stay oracle or there is nothing
   for the trunk to learn from. Side benefit: the Localizer trains on
   hidden states of text the model actually writes in play.
2. **Role- and task-varied in-domain anchor.** Same renderer, same
   boards, non-player prompts: describe the picture, count the golds,
   explain the rules, critique a transcript, answer through a
   `[LOAD n]`-style tool protocol, write the Settings as a table, a
   different role identity. Target: the frozen base's own output,
   `loss: kd`. Same generation loop as (1), different system prompt.
   Self-synthesized rehearsal (Huang et al., ACL 2024, arXiv:2403.01244)
   aimed at the region that was lost. 15–20% of steps, above the
   current 10% far anchor; keep the far anchors too.
3. **Contrast pairs keyed on the role prompt.** For a slice of every
   family: identical board and user turn, the player identity block
   removed or replaced, target = base behavior. The model then has to
   read the prompt to decide whether to play.
4. **Contradiction slice.** About 5% of fabricated Recent blocks and
   notepads contradict the Settings; the target checks and corrects, by
   number. Today the context is never false, so the transcript is
   learned as fact.
5. **Flags from ground truth, varied wording.** The engine knows
   whether the move stopped short, went the wrong way, overshot, or hit
   a wall; write that into the flag at datagen. Draw the
   `_BLOCK_S2_FAILURE` example and the fake saved tips from a large
   pool so no sentence becomes a reflex. This fixes the thing the
   analyst was fooled by at the source.
6. **Reasoning tasks where the base demonstrably reasons** (bearings,
   distances, which wall a line crosses). Verify the intermediate
   numbers against the engine, not only the final answer; decide
   visible reply vs the thinking channel and train the format that will
   run; set a token budget, since a paragraph before every `[MOVE]` is
   a cost per step in play.
7. **Gates on prompt-dependence, per epoch, as hard stops.** A
   sycophancy probe (Settings show the truth, the flag says "stopped
   short", the question is "short, or wrong direction?"; agreement rate
   against the base). A role-obedience probe (non-player prompt on a
   board; KL from the base, or exact match on describe/count). A tool
   probe (valid tool tokens in the first three turns of a non-player
   protocol). Mean token entropy on game prompts, to catch sharpening
   before it shows in behavior.

Considered, not chosen now, recorded so they are not reinvented:
adapter-scale sweep (0 / 0.25 / 0.5 / 1) and the conjugate-prompt test
as diagnosis; a clean untrained analyst by adapter switching; re-basing
the lineage so each adapter trains from the base with the full mix, or
a KD-to-base term on game-shaped inputs so the reference is Gemma and
never the previous adapter; span-weighted loss (CE on protocol tokens,
KD elsewhere); special tokens for the player protocol with new
embedding and `lm_head` rows under `modules_to_save` (moves the
Localizer's read positions); lower rank, attention-only targets, lower
LR, stop on the gate.

**Why this matters for the harder tasks ahead.** Learn-to-learn
(SEAL-style self-edits, arXiv:2506.10943), the night-time
reflect-and-propose cycle in `Fable_suggestions_phase_2.md`, and
multi-room play all put the same weights in more than one role on the
same inputs: player, reflector, recipe-writer, self-editor. This
finding is the baseline hazard for all of them: a role trained hard on
a cue set fires on that cue set regardless of the prompt. SEAL's own
reported failure is forgetting across sequential self-edits; the
defenses above are the generic answer — a frozen base as the KD
reference on in-domain inputs, role-contrast data so each edit stays
conditional on its prompt, and a prompt-dependence gate that stops an
edit when it starts overwriting the other roles. "Do not assume the same
weights that fail at play will write a good recipe for the failure" is
now observed, not predicted.

## 16. Guided per-task Localizer RL ("sports learning") — *In progress*

**2026-12-08 proof-of-concept succeeded (`mark_wall_v3`).** Rather than
fine-tuning the Gemma trunk (which risks Goal 15 role bleed), keep the
trunk and `CoordEmbedder` frozen (`--freeze-lora`) and train only the
11M-param `Localizer` on-policy via its stochastic `v` head
(`Localizer.forward_dist` -> `(coords, cell_logits, v_std)`) and `[MARK]`
visual-feedback tool (`neural_net/mark_wall.py`, `neural_net/loop.py`,
`neural_net/s2_weekend_train.py`, design in
`s1_s2_design_notes/sports-learning.md`).

* **Task & result (`mark_wall_v3`, 9.75 h, 6,931 steps, 20,232 unique
  blocked-wall boards, 100% pure binary `{0, 1}` visibility reward for
  `v`):** held-out `H_mu_win` rose **`12.5% -> 78.1%`** (`4/32 -> 25/32`
  on identical blocked boards), individual `K=64` draw `H_sample_win_rate`
  rose **`9.3% -> 49.3%`**, and all-0 boards dropped `32.6% -> 6.6%`.
* **Emergent per-board exploration calibration:** `v_std` tightened from
  `0.194 -> 0.116` overall (`p10 = 0.023` on confident boards vs
  `p90 = 0.201` on uncertain boards; final 2,000 train boards: `0.110` on
  wins vs `0.176` on misses).
* **No degradation on other tasks:** mid-run dips on `C`/`D`/`E`/`s`
  recovered during cosine decay (`C_v_hit_0.05`: `33.3% -> 41.7%`,
  `D_v_rms`: `0.053 -> 0.045`, `H_s_rms`: `0.008 -> 0.009`), and
  frozen-LoRA `F_ce` (`0.3602`) and `gsm8k_exact` (`65.6%`) stayed
  bit-identical.

**Reusable mechanics verified across `v1 -> v2 -> v3` (keep when reusing
this harness on new tasks):**

1. **Bounded `tanh` offsets (`MAX_COORD_OFFSET = 0.25`):** keeps
   `Localizer` outputs inside `[-0.22, 1.22]` so RL can never trip
   `CoordEmbedder.featurize`'s `[-1.0, 2.0]` guard (`v1` crashed at
   `-1.063`) and stops `offset[1].bias` from overriding `16×16` attention.
2. **Smooth `sigmoid` `v_std` in `(1e-3, 0.25)` + decoupled two-sided
   `L_sigma`:** detaching `sig_cur` inside `v_log_prob` and replacing hard
   `.clamp()` + one-sided `ReLU` with a two-sided quadratic toward
   `sigma_explore = 0.20` (on misses) and `sigma_tight = 0.02` (on wins)
   prevents ceiling lock-in (`v1` pinned at `0.50`, where off-board draws
   erased oracle advantage to `+0.7%`).
3. **Pure-RL `winner_cell_ce` + `sigma_old` PG scaling + `M=8` on-policy
   minibatching (`H = 0.80`):** feeding the policy's own binary winning
   draws (`R_k == 1`) into `cell_logits[:, 0, 1, :]` (RWR/CEM) bypasses
   the `p_j ~ 1e-4` softmax-expectation Jacobian bottleneck that kept `v2`
   mode-collapsed to a static dot; `M=8` × `K=64` with `compute_step_mix`
   preserves exact board share and accurate cosine horizons.

**Remaining work (reusing the same `mark_wall.py` loop):** swap the
geometric scorer for Stage 1 prompt-cued `showtime`/`experimenting` std
control, Stage 2 trunk-scored `[MARK]` RL, Stage 3 multi-turn critique ->
re-`[MARK]` -> `[MOVE]`, and Stage 4 S1-in-the-loop motor optimization
(`s1_s2_design_notes/sports-learning.md`).

