# 实验结果汇总(全部 run)

> 评测口径:规则评测 `src/autodrive/eval/metrics.py`(**非** LLM judge)。预测严格解析,解析不出记 `UNPARSED`、不兜底。**头条指标 = macro-F1**(测试集 75% 是多数类,joint accuracy 会被拉高,仅作参考)。测试集 1299 条。数据源:`output/experiments/summary_latest.csv`(28 行)。

## 1. 总表(按 speed macro-F1 降序)

| Run                                    | 任务            | 模型        | 视觉        | 均衡              | PEFT | rank | steps | joint acc | speed acc | path acc | **speed F1** | **path F1** | parse fail |
| -------------------------------------- | ------------- | --------- | --------- | --------------- | ---- | ---- | ----- | --------- | --------- | -------- | ------------ | ----------- | ---------- |
| qwen3b_lora_rank16_q7_orpo_1epoch      | q6            | Qwen3B    | single    | balanced_subset | lora | 16   | 150   | 0.829     | 0.925     | 0.898    | **0.460**    | **0.367**   | 0.000      |
| qwen3b_single_lora_rank16_cot_schema_2 | q6_cot_schema | Qwen3B    | single    | balanced_subset | lora | 16   | 254   | 0.764     | 0.869     | 0.881    | **0.460**    | **0.377**   | 0.000      |
| qwen3b_dora_rank32_balanced_subset_2ep | q6            | Qwen3B    | single    | balanced_subset | dora | 32   | 4070  | 0.685     | 0.934     | 0.738    | **0.447**    | **0.287**   | 0.000      |
| qwen3b_dora_rank32_balanced_subset     | q6            | Qwen3B    | single    | balanced_subset | dora | 32   | 300   | 0.620     | 0.935     | 0.667    | **0.446**    | **0.269**   | 0.000      |
| qwen3b_lora_rank16_q7_orpo_smoke       | q6            | Qwen3B    | single    | balanced_subset | lora | 16   | 120   | 0.744     | 0.932     | 0.797    | **0.446**    | **0.396**   | 0.000      |
| qwen3b_lora_rank16_balanced_subset_2ep | q6            | Qwen3B    | single    | balanced_subset | lora | 16   | 4070  | 0.729     | 0.928     | 0.787    | **0.446**    | **0.399**   | 0.000      |
| qwen3b_lora_rank64_balanced_subset     | q6            | Qwen3B    | single    | balanced_subset | lora | 64   | 300   | 0.346     | 0.935     | 0.370    | **0.440**    | **0.176**   | 0.000      |
| qwen3b_lora_rank16_balanced_subset     | q6            | Qwen3B    | single    | balanced_subset | lora | 16   | 300   | 0.732     | 0.936     | 0.781    | **0.440**    | **0.319**   | 0.000      |
| qwen3b_lora_rank32_balanced_subset     | q6            | Qwen3B    | single    | balanced_subset | lora | 32   | 300   | 0.522     | 0.935     | 0.553    | **0.440**    | **0.251**   | 0.000      |
| gemma_e4b_lora_rank32_balanced_subset_ | q6            | Gemma-E4B | single    | balanced_subset | lora | 32   | 4070  | 0.730     | 0.800     | 0.894    | **0.308**    | **0.340**   | 0.082      |
| qwen3b_lora_q6_reason_unbalanced_singl | q6_reason     | Qwen3B    | single    | none            | lora | 32   | 80    | 0.762     | 0.855     | 0.884    | **0.308**    | **0.331**   | 0.001      |
| qwen7b_video4f_cot_schema              | q6            | Qwen7B    | video     | none            | lora | 32   | zs    | 0.766     | 0.871     | 0.885    | **0.286**    | **0.262**   | 0.000      |
| gemma4_e4b_zeroshot                    | q6            | Gemma-E4B | multiview | none            | lora | 32   | zs    | 0.764     | 0.865     | 0.888    | **0.281**    | **0.292**   | 0.000      |
| gemma_e4b_lora_rank32_cot_schema_2epoc | q6_cot_schema | Gemma-E4B | single    | balanced_subset | lora | 32   | 4070  | 0.769     | 0.850     | 0.905    | **0.269**    | **0.403**   | 0.000      |
| qwen3b_multiview                       | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.730     | 0.808     | 0.881    | **0.244**    | **0.251**   | 0.000      |
| qwen3b_q6_simple                       | q6_simple     | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.727     | 0.808     | 0.884    | **0.240**    | **0.283**   | 0.000      |
| qwen3b_image_only                      | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.594     | 0.664     | 0.881    | **0.236**    | **0.187**   | 0.000      |
| qwen3b_video_front_4f                  | q6            | Qwen3B    | video     | none            | lora | 32   | zs    | 0.721     | 0.791     | 0.885    | **0.234**    | **0.271**   | 0.000      |
| qwen2_5_vl_3b_zeroshot                 | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.708     | 0.782     | 0.883    | **0.233**    | **0.282**   | 0.000      |
| qwen2_5_vl_3b_zeroshot                 | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.708     | 0.782     | 0.883    | **0.233**    | **0.282**   | 0.000      |
| qwen3b_with_text                       | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.708     | 0.782     | 0.883    | **0.233**    | **0.282**   | 0.000      |
| qwen3b_q6_natural                      | q6            | Qwen3B    | multiview | none            | lora | 32   | zs    | 0.708     | 0.782     | 0.883    | **0.233**    | **0.282**   | 0.000      |
| qwen3b_single_front                    | q6            | Qwen3B    | single    | none            | lora | 32   | zs    | 0.708     | 0.782     | 0.883    | **0.233**    | **0.282**   | 0.000      |
| gemma_e4b_lora_rank32_balanced_subset  | q6            | Gemma-E4B | single    | balanced_subset | lora | 32   | 300   | 0.764     | 0.855     | 0.898    | **0.231**    | **0.351**   | 0.008      |
| qwen3b_lora_q6_reason_balanced_single  | q6_reason     | Qwen3B    | single    | upsample        | lora | 32   | 80    | 0.082     | 0.173     | 0.786    | **0.210**    | **0.302**   | 0.001      |
| qwen3b_lora_q6_balanced_single         | q6            | Qwen3B    | single    | upsample        | lora | 32   | 80    | 0.004     | 0.127     | 0.039    | **0.184**    | **0.016**   | 0.000      |
| qwen2_5_vl_7b_zeroshot                 | q6            | Qwen7B    | multiview | none            | lora | 32   | zs    | 0.162     | 0.184     | 0.711    | **0.117**    | **0.170**   | 0.200      |
| qwen2_5_vl_7b_zeroshot                 | q6            | Qwen7B    | multiview | none            | lora | 32   | zs    | 0.162     | 0.184     | 0.711    | **0.117**    | **0.170**   | 0.200      |

## 2. SPEED 各类召回率(recall)

| Run | KEEP | ACCELERATE | DECELERATE | STOP |
|---|---|---|---|---|
| qwen3b_lora_rank16_q7_orpo_1epoch | 0.943 | 0.000 | 0.048 | 0.948 |
| qwen3b_single_lora_rank16_cot_schema_2 | 0.905 | 0.000 | 0.250 | 0.785 |
| qwen3b_dora_rank32_balanced_subset_2ep | 0.954 | 0.000 | 0.000 | 0.948 |
| qwen3b_dora_rank32_balanced_subset | 0.962 | 0.000 | 0.000 | 0.903 |
| qwen3b_lora_rank16_q7_orpo_smoke | 0.954 | 0.000 | 0.000 | 0.935 |
| qwen3b_lora_rank16_balanced_subset_2ep | 0.952 | 0.000 | 0.000 | 0.916 |
| qwen3b_lora_rank64_balanced_subset | 0.980 | 0.000 | 0.000 | 0.760 |
| qwen3b_lora_rank16_balanced_subset | 0.987 | 0.000 | 0.000 | 0.727 |
| qwen3b_lora_rank32_balanced_subset | 0.984 | 0.000 | 0.000 | 0.740 |
| gemma_e4b_lora_rank32_balanced_subset_ | 0.903 | 0.000 | 0.000 | 0.188 |
| qwen3b_lora_q6_reason_unbalanced_singl | 0.961 | 0.000 | 0.000 | 0.227 |
| qwen7b_video4f_cot_schema | 0.995 | 0.000 | 0.000 | 0.123 |
| gemma4_e4b_zeroshot | 0.988 | 0.000 | 0.000 | 0.110 |
| gemma_e4b_lora_rank32_cot_schema_2epoc | 0.978 | 0.000 | 0.025 | 0.067 |
| qwen3b_multiview | 0.936 | 0.200 | 0.000 | 0.013 |
| qwen3b_q6_simple | 0.937 | 0.200 | 0.000 | 0.006 |
| qwen3b_image_only | 0.759 | 0.000 | 0.286 | 0.052 |
| qwen3b_video_front_4f | 0.918 | 0.200 | 0.000 | 0.000 |
| qwen2_5_vl_3b_zeroshot | 0.907 | 0.200 | 0.000 | 0.000 |
| qwen2_5_vl_3b_zeroshot | 0.907 | 0.200 | 0.000 | 0.000 |
| qwen3b_with_text | 0.907 | 0.200 | 0.000 | 0.000 |
| qwen3b_q6_natural | 0.907 | 0.200 | 0.000 | 0.000 |
| qwen3b_single_front | 0.907 | 0.200 | 0.000 | 0.000 |
| gemma_e4b_lora_rank32_balanced_subset | 0.993 | 0.000 | 0.000 | 0.000 |
| qwen3b_lora_q6_reason_balanced_single | 0.089 | 0.200 | 0.905 | 0.682 |
| qwen3b_lora_q6_balanced_single | 0.003 | 0.000 | 1.000 | 0.916 |
| qwen2_5_vl_7b_zeroshot | 0.077 | 0.000 | 0.048 | 0.987 |
| qwen2_5_vl_7b_zeroshot | 0.077 | 0.000 | 0.048 | 0.987 |

## 3. PATH 各类召回率(recall)

| Run | STRAIGHT | RIGHT_TURN | LEFT_TURN | RIGHT_CHANGE | LEFT_CHANGE |
|---|---|---|---|---|---|
| qwen3b_lora_rank16_q7_orpo_1epoch | 0.983 | 0.333 | 0.339 | 0.000 | 0.000 |
| qwen3b_single_lora_rank16_cot_schema_2 | 0.963 | 0.453 | 0.371 | 0.000 | 0.000 |
| qwen3b_dora_rank32_balanced_subset_2ep | 0.780 | 0.394 | 0.661 | 0.000 | 0.000 |
| qwen3b_dora_rank32_balanced_subset | 0.684 | 0.742 | 0.565 | 0.000 | 0.000 |
| qwen3b_lora_rank16_q7_orpo_smoke | 0.819 | 0.803 | 0.677 | 0.231 | 0.000 |
| qwen3b_lora_rank16_balanced_subset_2ep | 0.807 | 0.788 | 0.694 | 0.308 | 0.000 |
| qwen3b_lora_rank64_balanced_subset | 0.339 | 0.621 | 0.823 | 0.000 | 0.000 |
| qwen3b_lora_rank16_balanced_subset | 0.822 | 0.667 | 0.484 | 0.000 | 0.000 |
| qwen3b_lora_rank32_balanced_subset | 0.549 | 0.803 | 0.597 | 0.000 | 0.000 |
| gemma_e4b_lora_rank32_balanced_subset_ | 0.985 | 0.242 | 0.290 | 0.000 | 0.000 |
| qwen3b_lora_q6_reason_unbalanced_singl | 0.972 | 0.348 | 0.210 | 0.000 | 0.000 |
| qwen7b_video4f_cot_schema | 0.991 | 0.182 | 0.048 | 0.000 | 0.000 |
| gemma4_e4b_zeroshot | 0.995 | 0.091 | 0.145 | 0.000 | 0.071 |
| gemma_e4b_lora_rank32_cot_schema_2epoc | 0.994 | 0.400 | 0.371 | 0.000 | 0.000 |
| qwen3b_multiview | 0.990 | 0.091 | 0.097 | 0.000 | 0.000 |
| qwen3b_q6_simple | 0.990 | 0.136 | 0.097 | 0.000 | 0.071 |
| qwen3b_image_only | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen3b_video_front_4f | 0.993 | 0.152 | 0.048 | 0.000 | 0.071 |
| qwen2_5_vl_3b_zeroshot | 0.987 | 0.212 | 0.048 | 0.000 | 0.071 |
| qwen2_5_vl_3b_zeroshot | 0.987 | 0.212 | 0.048 | 0.000 | 0.071 |
| qwen3b_with_text | 0.987 | 0.212 | 0.048 | 0.000 | 0.071 |
| qwen3b_q6_natural | 0.987 | 0.212 | 0.048 | 0.000 | 0.071 |
| qwen3b_single_front | 0.987 | 0.212 | 0.048 | 0.000 | 0.071 |
| gemma_e4b_lora_rank32_balanced_subset | 0.987 | 0.318 | 0.258 | 0.000 | 0.000 |
| qwen3b_lora_q6_reason_balanced_single | 0.848 | 0.394 | 0.403 | 0.000 | 0.000 |
| qwen3b_lora_q6_balanced_single | 0.000 | 0.773 | 0.000 | 0.000 | 0.000 |
| qwen2_5_vl_7b_zeroshot | 0.808 | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen2_5_vl_7b_zeroshot | 0.808 | 0.000 | 0.000 | 0.000 | 0.000 |

## 4. 混淆矩阵(头条 run)


### Qwen3B q7→ORPO 1epoch(speed F1 最佳 0.460,joint 0.829)

**SPEED**

![Qwen3B q7→ORPO 1epoch(speed F1 最佳 0.460,joint 0.829) SPEED](../output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_speed.png)

**PATH**

![Qwen3B q7→ORPO 1epoch(speed F1 最佳 0.460,joint 0.829) PATH](../output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_path.png)

**Joint**

![Qwen3B q7→ORPO 1epoch(speed F1 最佳 0.460,joint 0.829) Joint](../output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval/cm_joint.png)


### Qwen3B CoT-schema(speed 0.460 / path 0.377)

**SPEED**

![Qwen3B CoT-schema(speed 0.460 / path 0.377) SPEED](../output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_speed.png)

**PATH**

![Qwen3B CoT-schema(speed 0.460 / path 0.377) PATH](../output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_path.png)

**Joint**

![Qwen3B CoT-schema(speed 0.460 / path 0.377) Joint](../output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval/cm_joint.png)


### Qwen3B 均衡子集 SFT 2ep(path F1 最佳 0.399)

**SPEED**

![Qwen3B 均衡子集 SFT 2ep(path F1 最佳 0.399) SPEED](../output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_speed.png)

**PATH**

![Qwen3B 均衡子集 SFT 2ep(path F1 最佳 0.399) PATH](../output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_path.png)

**Joint**

![Qwen3B 均衡子集 SFT 2ep(path F1 最佳 0.399) Joint](../output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval/cm_joint.png)


### Qwen3B zero-shot(多数类基线)

**SPEED**

![Qwen3B zero-shot(多数类基线) SPEED](../output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_speed.png)

**PATH**

![Qwen3B zero-shot(多数类基线) PATH](../output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_path.png)

**Joint**

![Qwen3B zero-shot(多数类基线) Joint](../output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval/cm_joint.png)


### Qwen7B zero-shot(20% 解析失败)

**SPEED**

![Qwen7B zero-shot(20% 解析失败) SPEED](../output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_speed.png)

**PATH**

![Qwen7B zero-shot(20% 解析失败) PATH](../output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_path.png)

**Joint**

![Qwen7B zero-shot(20% 解析失败) Joint](../output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval/cm_joint.png)


### Qwen3B 全量上采样翻车(joint 0.004)

**SPEED**

![Qwen3B 全量上采样翻车(joint 0.004) SPEED](../output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_speed.png)

**PATH**

![Qwen3B 全量上采样翻车(joint 0.004) PATH](../output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_path.png)

**Joint**

![Qwen3B 全量上采样翻车(joint 0.004) Joint](../output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval/cm_joint.png)


## 5. 全部 run 的混淆矩阵索引

| Run | eval 目录 |
|---|---|
| qwen3b_lora_rank16_q7_orpo_1epoch | `output/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch/qwen3b_lora_rank16_q7_orpo_1epoch/eval` ✅ |
| qwen3b_single_lora_rank16_cot_schema_2 | `output/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch/qwen3b_single_lora_rank16_cot_schema_2epoch/eval` ✅ |
| qwen3b_dora_rank32_balanced_subset_2ep | `output/experiments/q6_balanced_subset_dora_rank32_2epoch/qwen3b_dora_rank32_balanced_subset_2epoch/eval` ✅ |
| qwen3b_dora_rank32_balanced_subset | `output/experiments/q6_balanced_subset_dora_rank32/qwen3b_dora_rank32_balanced_subset/eval` ✅ |
| qwen3b_lora_rank16_q7_orpo_smoke | `output/experiments/q6_orpo_q7_pref_3b_lora_rank16_smoke/qwen3b_lora_rank16_q7_orpo_smoke/eval` ✅ |
| qwen3b_lora_rank16_balanced_subset_2ep | `output/experiments/q6_balanced_subset_lora_rank16_2epoch/qwen3b_lora_rank16_balanced_subset_2epoch/eval` ✅ |
| qwen3b_lora_rank64_balanced_subset | `output/experiments/q6_balanced_subset_lora_rank64/qwen3b_lora_rank64_balanced_subset/eval` ✅ |
| qwen3b_lora_rank16_balanced_subset | `output/experiments/q6_balanced_subset_lora_rank16/qwen3b_lora_rank16_balanced_subset/eval` ✅ |
| qwen3b_lora_rank32_balanced_subset | `output/experiments/q6_balanced_subset_lora_rank32/qwen3b_lora_rank32_balanced_subset/eval` ✅ |
| gemma_e4b_lora_rank32_balanced_subset_ | `output/experiments/gemma_e4b_balanced_subset_lora_rank32_2epoch/gemma_e4b_lora_rank32_balanced_subset_2epoch/eval` ✅ |
| qwen3b_lora_q6_reason_unbalanced_singl | `output/experiments/q6_reason_3b_lora_unbalanced_single/qwen3b_lora_q6_reason_unbalanced_single/eval` ✅ |
| qwen7b_video4f_cot_schema | `output/experiments/qwen7b_temporal_cot_schema/qwen7b_video4f_cot_schema/eval` ✅ |
| gemma4_e4b_zeroshot | `output/experiments/compare_zeroshot_vlms/gemma4_e4b_zeroshot/eval` ✅ |
| gemma_e4b_lora_rank32_cot_schema_2epoc | `output/experiments/gemma_e4b_cot_schema_lora_rank32_2epoch/gemma_e4b_lora_rank32_cot_schema_2epoch/eval` ✅ |
| qwen3b_multiview | `output/experiments/compare_visual_input/qwen3b_multiview/eval` ✅ |
| qwen3b_q6_simple | `output/experiments/compare_label_format/qwen3b_q6_simple/eval` ✅ |
| qwen3b_image_only | `output/experiments/compare_text_ablation/qwen3b_image_only/eval` ✅ |
| qwen3b_video_front_4f | `output/experiments/compare_visual_input/qwen3b_video_front_4f/eval` ✅ |
| qwen2_5_vl_3b_zeroshot | `output/experiments/compare_model_size/qwen2_5_vl_3b_zeroshot/eval` ✅ |
| qwen2_5_vl_3b_zeroshot | `output/experiments/compare_zeroshot_vlms/qwen2_5_vl_3b_zeroshot/eval` ✅ |
| qwen3b_with_text | `output/experiments/compare_text_ablation/qwen3b_with_text/eval` ✅ |
| qwen3b_q6_natural | `output/experiments/compare_label_format/qwen3b_q6_natural/eval` ✅ |
| qwen3b_single_front | `output/experiments/compare_visual_input/qwen3b_single_front/eval` ✅ |
| gemma_e4b_lora_rank32_balanced_subset | `output/experiments/gemma_e4b_balanced_subset_lora_rank32/gemma_e4b_lora_rank32_balanced_subset/eval` ✅ |
| qwen3b_lora_q6_reason_balanced_single | `output/experiments/q6_reason_3b_lora_balanced_single/qwen3b_lora_q6_reason_balanced_single/eval` ✅ |
| qwen3b_lora_q6_balanced_single | `output/experiments/q6_3b_lora_balanced_single/qwen3b_lora_q6_balanced_single/eval` ✅ |
| qwen2_5_vl_7b_zeroshot | `output/experiments/compare_model_size/qwen2_5_vl_7b_zeroshot/eval` ✅ |
| qwen2_5_vl_7b_zeroshot | `output/experiments/compare_zeroshot_vlms/qwen2_5_vl_7b_zeroshot/eval` ✅ |
