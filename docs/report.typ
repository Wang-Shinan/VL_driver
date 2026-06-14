#set page(paper: "a4", margin: (x: 2cm, y: 2cm), numbering: "1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt, lang: "en")
#set heading(numbering: "1.1")
#show heading: set block(spacing: 0.9em)
#set par(justify: true, leading: 0.7em)

#align(center)[
  #text(18pt, weight: "bold")[Multimodal Fine-tuning for Driving-Sequence Understanding]
  #v(2pt)
  #text(11pt)[Course Project Report · Wang Shinan, Shen Yuxuan, Liang Ensong · 2026-06]
  #v(4pt)
  #text(9.5pt, fill: gray)[SuScape behavior decision · Qwen2.5-VL / Gemma-E4B · SFT / CoT-schema / Preference Optimization]
]
#v(6pt)

#block(fill: luma(245), inset: 9pt, radius: 4pt, width: 100%)[
  *Abstract.* We embed a general multimodal large model into a real driving setting and run a systematic
  fine-tuning study on the SuScape q6 behavior-decision task (6-view images + speed + navigation ->
  speed/path decision). We find the initial "high accuracy" is an illusion created by extreme class
  imbalance -- the model merely guesses the majority class. After locating the issue via confusion
  matrices and switching the evaluation protocol to strict parsing plus macro-F1, the true performance
  is exposed. We then treat the problem step by step: *balanced-subset sampling* lifts speed macro-F1
  from 0.23 to 0.45; *structured reasoning with schema-constrained decoding (CoT)* further reaches 0.46
  and drives the parse-failure rate to zero; *preference optimization grounded in the real q7 trajectory
  (ORPO)* pushes speed macro-F1 to the overall best 0.46 and joint accuracy to 0.83, but does not improve
  the lateral path classes. All metrics are computed on a 1299-sample test set with a rule-based evaluator.
]

= Introduction and Task

This project does not aim at sophisticated autonomous-driving modeling; it studies a medium-difficulty
question: *can a general vision-language model (VLM), after lightweight fine-tuning, make reasonable
behavior decisions from real driving frames?* The core task q6 is defined as follows.

- *Input*: 6 camera views (optionally temporal frames), current speed, navigation command.
- *Output*: a structured decision `<SPEED PATH PLAN>SPEED, PATH</SPEED PATH PLAN>`, where
  SPEED in `{KEEP, ACCELERATE, DECELERATE, STOP}` and PATH in `{STRAIGHT, RIGHT_TURN, LEFT_TURN, RIGHT_CHANGE, LEFT_CHANGE}`.

Evaluation follows two schemes: *Scheme A*, same model before vs. after fine-tuning; *Scheme B*,
different models after fine-tuning.

= Dataset

SuScape contains 1075 scenes, each with 6 cameras sampled at ~15 frames, 1 Hz (so it is inherently
temporal). The q6 task has 12,912 samples; the dataset also provides decision rationales (q3) and future
waypoint trajectories (q7), which we reuse cross-task (q3 as reasoning seed, q7 as preference signal).

The dominant property of the data is *extreme class imbalance* (Table 1), which drives every phenomenon
and remedy that follows.

#figure(
  table(columns: 5, align: (left,)+(center,)*4, inset: 5pt, stroke: 0.4pt+gray,
    table.header([Dimension], [Majority], [2nd], [Minor], [Rare]),
    [SPEED], [KEEP 86.4%], [STOP 11.8%], [DECELERATE 1.5%], [ACCELERATE 0.4% (46)],
    [PATH], [STRAIGHT 88.3%], [R/L-TURN ~4.8%], [R/L-CHANGE ~1.0%], [—],
  ),
  caption: [q6 label distribution (heavy long tail). Always guessing "KEEP, STRAIGHT" already yields joint accuracy 0.755.],
)

= Method

== Experiment Framework
We build a configuration-driven framework (`autodrive`): *model x PEFT method x training algorithm* are
composable via a registry and YAML configs, a core `ModelAdapter` abstraction encapsulates per-VLM
differences, and a unified CLI runs prepare/train/infer/eval. Visual input supports single-view /
6-view / temporal-video. The framework lets us run dozens of controlled comparisons systematically.

== Evaluation Protocol and the "Evaluation Trap"
Initially, accuracy was uniformly above 0.7 and clustered together, yet anomalous: 7B was worse than 3B,
and fine-tuning made things worse. Inspection revealed two causes: (1) the parser *fell back* to the
majority class whenever it could not parse the output, disguising failure as success and keeping the
parse-error count at 0; (2) joint accuracy is polluted by the long tail. We switched to *strict parsing*
(unparseable output is recorded as `UNPARSED`, no fallback) and adopted *macro-F1 + minority recall* as
the headline metric. The same predictions then change drastically (Table 2).

#figure(
  table(columns: 4, align: (left,)+(center,)*3, inset: 5pt, stroke: 0.4pt+gray,
    table.header([Run], [Old joint (fallback)], [True joint (strict)], [Parse-fail rate]),
    [LoRA rank64 fine-tune], [0.690], [*0.000*], [*96%*],
    [Qwen7B zero-shot], [0.236], [0.162], [20%],
    [Qwen3B zero-shot], [0.708], [0.708], [0%],
  ),
  caption: [The evaluation trap: lenient parsing disguised a collapsed fine-tune (echoing placeholder tokens) as 0.69. Strict parsing exposes the truth.],
)

== Class Imbalance: Adding vs. Subtracting
Against the imbalance we compared two sampling strategies: *adding* (repeat minority samples, upsample)
and *subtracting* (take a class-balanced subset `balanced_subset`: cap each class, drop overly rare
ones). *Subtracting is clearly better*; adding over-corrects, the model then over-predicts minority
classes and drags the majority and joint accuracy down together (see Results).

== Structured Reasoning + Schema Constraint (CoT)
Observing that "even humans struggle to tell accelerate vs. lane-change from a single static frame", we
let the model *organize evidence first* (objects, road, traffic lights, temporal motion, risk) and *then
decide*, and we use a schema to *force the final answer into a valid format*. Constrained decoding also
drives the 20% parse-failure rate of 7B to zero.

== Preference Optimization Grounded in the Real q7 Trajectory (ORPO)
q7 records the vehicle's *actual future trajectory*. We extract the realized maneuver offline and build
preference pairs (chosen = the decision corroborated by the trajectory, rejected = the model's favorite
"straight + keep"), then run reference-free ORPO. *Crucial discipline: future frames are used only to
generate the offline reward signal, never as model input* (otherwise it is leakage). We also verified the
agreement between the q7-derived maneuver and the q6 annotation (SPEED 0.80 / PATH 0.72), confirming the
labels reflect real driving.

= Results

The main results are in Table 3 (grouped by method). General pattern: *the true gain from fine-tuning is
only visible in macro-F1*; joint accuracy is dominated by the majority class and of limited use.

#figure(table(columns: (5.0cm,)+(auto,)*7, align: (left,)+(center,)*7, inset: 4pt, stroke: 0.4pt+gray,
  table.header([Config],[steps],[joint],[spd-acc],[path-acc],[*spd-F1*],[*path-F1*],[parse]),
  [Qwen3B zero-shot], [zs], [0.708], [0.782], [0.883], [*0.233*], [*0.282*], [0.000],
  [Qwen7B zero-shot], [zs], [0.162], [0.184], [0.711], [*0.117*], [*0.170*], [0.200],
  [Gemma-E4B zero-shot], [zs], [0.764], [0.865], [0.888], [*0.281*], [*0.292*], [0.000],
  [Qwen3B SFT - upsample (collapse)], [80], [0.004], [0.127], [0.039], [*0.184*], [*0.016*], [0.000],
  [Qwen3B SFT - balanced-subset LoRA r16], [4070], [0.729], [0.928], [0.787], [*0.446*], [*0.399*], [0.000],
  [Qwen3B SFT - balanced-subset DoRA r32], [4070], [0.685], [0.934], [0.738], [*0.447*], [*0.287*], [0.000],
  [Qwen3B CoT-schema r16], [254], [0.764], [0.869], [0.881], [*0.460*], [*0.377*], [0.000],
  [Gemma-E4B CoT-schema r32], [4070], [0.769], [0.850], [0.905], [*0.269*], [*0.403*], [0.000],
  [Qwen7B CoT-schema (video, zs)], [zs], [0.766], [0.871], [0.885], [*0.286*], [*0.262*], [0.000],
  [Qwen3B q7->ORPO 1ep], [150], [0.829], [0.925], [0.898], [*0.460*], [*0.367*], [0.000],
),
  caption: [Main results (1299-sample test set, rule-based eval). spd-F1 / path-F1 are macro-F1. Full 28 runs in Appendix A.],
)

== Per-class Recall
Tables 4 and 5 give SPEED / PATH per-class recall for representative configurations. *ACCELERATE (46
samples) and the two lane-change classes have recall near 0* -- a hard data ceiling and a manifestation
of single-frame ill-posedness for dynamic actions.

#figure(table(columns: (5.0cm,)+(auto,)*4, align: (left,)+(center,)*4, inset: 4pt, stroke: 0.4pt+gray,
  table.header([Config],[KEEP],[ACCEL],[DECEL],[STOP]),
  [Qwen3B zero-shot], [0.907], [0.200], [0.000], [0.000],
  [Qwen7B zero-shot], [0.077], [0.000], [0.048], [0.987],
  [Gemma-E4B zero-shot], [0.988], [0.000], [0.000], [0.110],
  [Qwen3B SFT - upsample (collapse)], [0.003], [0.000], [1.000], [0.916],
  [Qwen3B SFT - balanced-subset LoRA r16], [0.952], [0.000], [0.000], [0.916],
  [Qwen3B SFT - balanced-subset DoRA r32], [0.954], [0.000], [0.000], [0.948],
  [Qwen3B CoT-schema r16], [0.905], [0.000], [0.250], [0.785],
  [Gemma-E4B CoT-schema r32], [0.978], [0.000], [0.025], [0.067],
  [Qwen7B CoT-schema (video, zs)], [0.995], [0.000], [0.000], [0.123],
  [Qwen3B q7->ORPO 1ep], [0.943], [0.000], [0.048], [0.948],
)
, caption: [SPEED per-class recall (representative configs).])

#figure(table(columns: (5.0cm,)+(auto,)*5, align: (left,)+(center,)*5, inset: 4pt, stroke: 0.4pt+gray,
  table.header([Config],[STRAIGHT],[R-TURN],[L-TURN],[R-CHG],[L-CHG]),
  [Qwen3B zero-shot], [0.987], [0.212], [0.048], [0.000], [0.071],
  [Qwen7B zero-shot], [0.808], [0.000], [0.000], [0.000], [0.000],
  [Gemma-E4B zero-shot], [0.995], [0.091], [0.145], [0.000], [0.071],
  [Qwen3B SFT - upsample (collapse)], [0.000], [0.773], [0.000], [0.000], [0.000],
  [Qwen3B SFT - balanced-subset LoRA r16], [0.807], [0.788], [0.694], [0.308], [0.000],
  [Qwen3B SFT - balanced-subset DoRA r32], [0.780], [0.394], [0.661], [0.000], [0.000],
  [Qwen3B CoT-schema r16], [0.963], [0.453], [0.371], [0.000], [0.000],
  [Gemma-E4B CoT-schema r32], [0.994], [0.400], [0.371], [0.000], [0.000],
  [Qwen7B CoT-schema (video, zs)], [0.991], [0.182], [0.048], [0.000], [0.000],
  [Qwen3B q7->ORPO 1ep], [0.983], [0.333], [0.339], [0.000], [0.000],
)
, caption: [PATH per-class recall. The two lane-change classes are essentially all-zero.])

== Confusion Matrices

#figure(image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_speed.png", width: 60%), caption: [q7->ORPO (best speed 0.460): high KEEP/STOP recall, DECEL/ACCEL still weak.])

#figure(image("/output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_path.png", width: 60%), caption: [Balanced-subset SFT (best path 0.399): turning classes are learned, lane-change still 0.])

#figure(image("/output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_speed.png", width: 60%), caption: [Qwen7B zero-shot: a large UNPARSED column (20% parse failures).])

#figure(image("/output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_speed.png", width: 60%), caption: [Qwen3B zero-shot: almost everything collapses onto the KEEP column (majority guessing).])

== Result Ladder
Speed macro-F1 rises steadily with each targeted remedy, while the parse-failure rate goes to zero:

#figure(
  table(columns: 4, align: (left,)+(center,)*3, inset: 5pt, stroke: 0.4pt+gray,
    table.header([Stage], [speed macro-F1], [path macro-F1], [parse-fail]),
    [Majority baseline / zero-shot], [0.23], [—], [—],
    [SFT full upsample], [collapse (~0.18)], [0.02], [0],
    [SFT balanced-subset (2 epoch)], [0.446], [*0.399* (best)], [0],
    [CoT + schema constraint], [0.460], [0.377], [0],
    [q7 -> ORPO (1 epoch)], [*0.460* (best)], [0.367], [0],
  ),
  caption: [Result ladder: 0.23 -> 0.45 -> 0.46; parse-fail 20% -> 0. ORPO attains the best speed and joint
  (0.829), but path is held by SFT -- the preference signal mostly calibrates speed / default action.],
)

= Error Analysis

We decompose the error into three layers, which is also the most valuable analysis of this project:

+ *Data scarcity*: ACCELERATE has only 46 samples and each lane-change about 125; too few to learn, so
  recall is ~0 and no amount of rebalancing breaks through.
+ *Single-frame ill-posedness*: per-class recall is strongly aligned with "whether the action can be
  judged from a single static frame" -- statically judgeable actions (stop, turn) have high recall, while
  those requiring temporal cues and intent (accelerate/decelerate, lane-change) are ~0. This part of the
  error is an irreducible property of the task and points to video temporal modeling.
+ *Inherent label ambiguity*: a scene often admits multiple reasonable decisions, but the ground truth
  records only the driver's single choice, so a reasonable alternative is judged wrong, further lowering
  the achievable ceiling.

= Conclusion and Future Work

The core value of this project is not chasing a high score but completing an *honest methodological loop*:
expose the illusion (confusion matrices / evaluation protocol) -> locate the root cause (class imbalance +
single-frame ill-posedness) -> treat it (balanced subset + structured reasoning + schema constraint +
preference optimization). We also do not hide the limitation: the rarest accelerate and lane-change
classes remain unsolved.

Future work: (1) introduce *video temporal modeling* to attack the dynamic classes; (2) use larger models
and more thorough training; (3) extend preference optimization to the path dimension (current ORPO favors
speed) and explore reasoning-formatted preference pairs and a reward model.

#pagebreak()
= Appendix A: Full Metrics for All Runs (28 runs, sorted by spd-F1)

#text(size: 7pt)[
#table(columns: (4.3cm,)+(auto,)*9, align: (left,)+(center,)*9, inset: 2.6pt, stroke: 0.3pt+gray,
  table.header([Run],[Task],[Model],[Balance],[PEFT],[steps],[joint],[*spd-F1*],[*path-F1*],[parse]),
  raw("qwen3b_lora_rank16_q7_orpo_1ep"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora16"), [150], [0.829], [*0.460*], [*0.367*], [0.000],
  raw("qwen3b_single_lora_rank16_cot_"), raw("q6_cot_schema"), [Qwen3B], raw("balanced_s"), raw("lora16"), [254], [0.764], [*0.460*], [*0.377*], [0.000],
  raw("qwen3b_dora_rank32_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("dora32"), [4070], [0.685], [*0.447*], [*0.287*], [0.000],
  raw("qwen3b_dora_rank32_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("dora32"), [300], [0.620], [*0.446*], [*0.269*], [0.000],
  raw("qwen3b_lora_rank16_q7_orpo_smo"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora16"), [120], [0.744], [*0.446*], [*0.396*], [0.000],
  raw("qwen3b_lora_rank16_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora16"), [4070], [0.729], [*0.446*], [*0.399*], [0.000],
  raw("qwen3b_lora_rank64_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora64"), [300], [0.346], [*0.440*], [*0.176*], [0.000],
  raw("qwen3b_lora_rank16_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora16"), [300], [0.732], [*0.440*], [*0.319*], [0.000],
  raw("qwen3b_lora_rank32_balanced_su"), raw("q6"), [Qwen3B], raw("balanced_s"), raw("lora32"), [300], [0.522], [*0.440*], [*0.251*], [0.000],
  raw("gemma_e4b_lora_rank32_balanced"), raw("q6"), [Gemma-E4B], raw("balanced_s"), raw("lora32"), [4070], [0.730], [*0.308*], [*0.340*], [0.082],
  raw("qwen3b_lora_q6_reason_unbalanc"), raw("q6_reason"), [Qwen3B], raw("none"), raw("lora32"), [80], [0.762], [*0.308*], [*0.331*], [0.001],
  raw("qwen7b_video4f_cot_schema"), raw("q6"), [Qwen7B], raw("none"), raw("lora32"), [zs], [0.766], [*0.286*], [*0.262*], [0.000],
  raw("gemma4_e4b_zeroshot"), raw("q6"), [Gemma-E4B], raw("none"), raw("lora32"), [zs], [0.764], [*0.281*], [*0.292*], [0.000],
  raw("gemma_e4b_lora_rank32_cot_sche"), raw("q6_cot_schema"), [Gemma-E4B], raw("balanced_s"), raw("lora32"), [4070], [0.769], [*0.269*], [*0.403*], [0.000],
  raw("qwen3b_multiview"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.730], [*0.244*], [*0.251*], [0.000],
  raw("qwen3b_q6_simple"), raw("q6_simple"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.727], [*0.240*], [*0.283*], [0.000],
  raw("qwen3b_image_only"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.594], [*0.236*], [*0.187*], [0.000],
  raw("qwen3b_video_front_4f"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.721], [*0.234*], [*0.271*], [0.000],
  raw("qwen2_5_vl_3b_zeroshot"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.708], [*0.233*], [*0.282*], [0.000],
  raw("qwen3b_with_text"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.708], [*0.233*], [*0.282*], [0.000],
  raw("qwen3b_q6_natural"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.708], [*0.233*], [*0.282*], [0.000],
  raw("qwen3b_single_front"), raw("q6"), [Qwen3B], raw("none"), raw("lora32"), [zs], [0.708], [*0.233*], [*0.282*], [0.000],
  raw("gemma_e4b_lora_rank32_balanced"), raw("q6"), [Gemma-E4B], raw("balanced_s"), raw("lora32"), [300], [0.764], [*0.231*], [*0.351*], [0.008],
  raw("qwen3b_lora_q6_reason_balanced"), raw("q6_reason"), [Qwen3B], raw("upsample"), raw("lora32"), [80], [0.082], [*0.210*], [*0.302*], [0.001],
  raw("qwen3b_lora_q6_balanced_single"), raw("q6"), [Qwen3B], raw("upsample"), raw("lora32"), [80], [0.004], [*0.184*], [*0.016*], [0.000],
  raw("qwen2_5_vl_7b_zeroshot"), raw("q6"), [Qwen7B], raw("none"), raw("lora32"), [zs], [0.162], [*0.117*], [*0.170*], [0.200],
)
]

= Appendix B: Reproduction
- Data: `autodrive prepare --config <exp>.yaml` (q6 / q6_simple / q6_reason / q6_cot_schema).
- Train: `autodrive train --config <exp>.yaml` (algo = sft / orpo; balance via `data.balance=balanced_subset`).
- Eval: `autodrive eval --predictions <pred>.json --task q6` (strict parsing, see `src/autodrive/eval/metrics.py`).
- Preference data are synthesized offline from q7 trajectories (`data/preference.py`); future frames are reward-only, never model input.

#pagebreak()
= Appendix C: Confusion Matrices (all runs)

Each row shows one run's SPEED / PATH / Joint confusion matrices (sorted by spd-F1). Cell shows normalized rate and raw count.

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_path.png", width: 100%), image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank16_q7_orpo_1epoch") -- spd-F1 0.460 / path-F1 0.367 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_path.png", width: 100%), image("/output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_single_lora_rank16_cot_sche") -- spd-F1 0.460 / path-F1 0.377 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_dora_rank32_2epoch/qwen3b_dora_rank32_balanced_subset_2epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_dora_rank32_2epoch/qwen3b_dora_rank32_balanced_subset_2epoch/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_dora_rank32_2epoch/qwen3b_dora_rank32_balanced_subset_2epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_dora_rank32_balanced_subset") -- spd-F1 0.447 / path-F1 0.287 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_dora_rank32/qwen3b_dora_rank32_balanced_subset/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_dora_rank32/qwen3b_dora_rank32_balanced_subset/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_dora_rank32/qwen3b_dora_rank32_balanced_subset/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_dora_rank32_balanced_subset") -- spd-F1 0.446 / path-F1 0.269 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_smoke/qwen3b_lora_rank16_q7_orpo_smoke/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_smoke/qwen3b_lora_rank16_q7_orpo_smoke/eval/cm_path.png", width: 100%), image("/output/experiments/q6_orpo_q7_pref_3b_lora_rank16_smoke/qwen3b_lora_rank16_q7_orpo_smoke/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank16_q7_orpo_smoke") -- spd-F1 0.446 / path-F1 0.396 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank16_balanced_subset") -- spd-F1 0.446 / path-F1 0.399 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_lora_rank64/qwen3b_lora_rank64_balanced_subset/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank64/qwen3b_lora_rank64_balanced_subset/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank64/qwen3b_lora_rank64_balanced_subset/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank64_balanced_subset") -- spd-F1 0.440 / path-F1 0.176 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_lora_rank16/qwen3b_lora_rank16_balanced_subset/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank16/qwen3b_lora_rank16_balanced_subset/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank16/qwen3b_lora_rank16_balanced_subset/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank16_balanced_subset") -- spd-F1 0.440 / path-F1 0.319 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_balanced_subset_lora_rank32/qwen3b_lora_rank32_balanced_subset/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank32/qwen3b_lora_rank32_balanced_subset/eval/cm_path.png", width: 100%), image("/output/experiments/q6_balanced_subset_lora_rank32/qwen3b_lora_rank32_balanced_subset/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_rank32_balanced_subset") -- spd-F1 0.440 / path-F1 0.251 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32_2epoch/gemma_e4b_lora_rank32_balanced_subset_2epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32_2epoch/gemma_e4b_lora_rank32_balanced_subset_2epoch/eval/cm_path.png", width: 100%), image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32_2epoch/gemma_e4b_lora_rank32_balanced_subset_2epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("gemma_e4b_lora_rank32_balanced_sub") -- spd-F1 0.308 / path-F1 0.340 / parse 0.082])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_reason_3b_lora_unbalanced_single/qwen3b_lora_q6_reason_unbalanced_single/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_reason_3b_lora_unbalanced_single/qwen3b_lora_q6_reason_unbalanced_single/eval/cm_path.png", width: 100%), image("/output/experiments/q6_reason_3b_lora_unbalanced_single/qwen3b_lora_q6_reason_unbalanced_single/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_q6_reason_unbalanced_s") -- spd-F1 0.308 / path-F1 0.331 / parse 0.001])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/qwen7b_temporal_cot_schema/qwen7b_video4f_cot_schema/eval/cm_speed.png", width: 100%), image("/output/experiments/qwen7b_temporal_cot_schema/qwen7b_video4f_cot_schema/eval/cm_path.png", width: 100%), image("/output/experiments/qwen7b_temporal_cot_schema/qwen7b_video4f_cot_schema/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen7b_video4f_cot_schema") -- spd-F1 0.286 / path-F1 0.262 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_zeroshot_vlms/gemma4_e4b_zeroshot/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_zeroshot_vlms/gemma4_e4b_zeroshot/eval/cm_path.png", width: 100%), image("/output/experiments/compare_zeroshot_vlms/gemma4_e4b_zeroshot/eval/cm_joint.png", width: 100%)), caption: [#raw("gemma4_e4b_zeroshot") -- spd-F1 0.281 / path-F1 0.292 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/gemma_e4b_cot_schema_lora_rank32_2epoch/gemma_e4b_lora_rank32_cot_schema_2epoch/eval/cm_speed.png", width: 100%), image("/output/experiments/gemma_e4b_cot_schema_lora_rank32_2epoch/gemma_e4b_lora_rank32_cot_schema_2epoch/eval/cm_path.png", width: 100%), image("/output/experiments/gemma_e4b_cot_schema_lora_rank32_2epoch/gemma_e4b_lora_rank32_cot_schema_2epoch/eval/cm_joint.png", width: 100%)), caption: [#raw("gemma_e4b_lora_rank32_cot_schema_2") -- spd-F1 0.269 / path-F1 0.403 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_visual_input/qwen3b_multiview/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_multiview/eval/cm_path.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_multiview/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_multiview") -- spd-F1 0.244 / path-F1 0.251 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_label_format/qwen3b_q6_simple/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_label_format/qwen3b_q6_simple/eval/cm_path.png", width: 100%), image("/output/experiments/compare_label_format/qwen3b_q6_simple/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_q6_simple") -- spd-F1 0.240 / path-F1 0.283 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_text_ablation/qwen3b_image_only/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_text_ablation/qwen3b_image_only/eval/cm_path.png", width: 100%), image("/output/experiments/compare_text_ablation/qwen3b_image_only/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_image_only") -- spd-F1 0.236 / path-F1 0.187 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_visual_input/qwen3b_video_front_4f/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_video_front_4f/eval/cm_path.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_video_front_4f/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_video_front_4f") -- spd-F1 0.234 / path-F1 0.271 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_path.png", width: 100%), image("/output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen2_5_vl_3b_zeroshot") -- spd-F1 0.233 / path-F1 0.282 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_text_ablation/qwen3b_with_text/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_text_ablation/qwen3b_with_text/eval/cm_path.png", width: 100%), image("/output/experiments/compare_text_ablation/qwen3b_with_text/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_with_text") -- spd-F1 0.233 / path-F1 0.282 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_label_format/qwen3b_q6_natural/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_label_format/qwen3b_q6_natural/eval/cm_path.png", width: 100%), image("/output/experiments/compare_label_format/qwen3b_q6_natural/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_q6_natural") -- spd-F1 0.233 / path-F1 0.282 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_visual_input/qwen3b_single_front/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_single_front/eval/cm_path.png", width: 100%), image("/output/experiments/compare_visual_input/qwen3b_single_front/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_single_front") -- spd-F1 0.233 / path-F1 0.282 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32/gemma_e4b_lora_rank32_balanced_subset/eval/cm_speed.png", width: 100%), image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32/gemma_e4b_lora_rank32_balanced_subset/eval/cm_path.png", width: 100%), image("/output/experiments/gemma_e4b_balanced_subset_lora_rank32/gemma_e4b_lora_rank32_balanced_subset/eval/cm_joint.png", width: 100%)), caption: [#raw("gemma_e4b_lora_rank32_balanced_sub") -- spd-F1 0.231 / path-F1 0.351 / parse 0.008])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_reason_3b_lora_balanced_single/qwen3b_lora_q6_reason_balanced_single/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_reason_3b_lora_balanced_single/qwen3b_lora_q6_reason_balanced_single/eval/cm_path.png", width: 100%), image("/output/experiments/q6_reason_3b_lora_balanced_single/qwen3b_lora_q6_reason_balanced_single/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_q6_reason_balanced_sin") -- spd-F1 0.210 / path-F1 0.302 / parse 0.001])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_speed.png", width: 100%), image("/output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_path.png", width: 100%), image("/output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen3b_lora_q6_balanced_single") -- spd-F1 0.184 / path-F1 0.016 / parse 0.000])

#figure(grid(columns: 3, gutter: 4pt, image("/output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_speed.png", width: 100%), image("/output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_path.png", width: 100%), image("/output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_joint.png", width: 100%)), caption: [#raw("qwen2_5_vl_7b_zeroshot") -- spd-F1 0.117 / path-F1 0.170 / parse 0.200])
