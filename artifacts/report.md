# CausalTwin benchmark report

## Regime 1 (before drift)

- Causal graph: precision 1.0, recall 0.941, F1 **0.97** (correlation baseline F1 0.306, 77 false edges)
- Lever effects, predicted vs true: Pearson r **0.999**, MAE 3.1 pp, direction correct 100% of material levers, best lever predicted `feed_rate-` / true `feed_rate-`
- Recommended: **increase coolant_flow by 19.1%**: predicted -45% (90% CI 40-49%), **actual -46%** on the ground-truth plant
- Plans meeting target on the real plant: 5/5
- Advice quality (true risk change for a 10% move):
    - correlation: `spindle_speed+` -> failure risk +58%
    - predictive_ml: `cabinet_fan+` -> failure risk -0%
    - causal_twin: `feed_rate-` -> failure risk -45%
- Confidence score 87.1; placebo passed; split-half gap 14.6 pp

> Increasing **coolant_flow** by **19.1%** (22.4 -> 26.7 L/min) is predicted to cut failure risk from **15.0%** to **8.2%** per cycle (-45%, 90% CI 40% to 49%).
>
> Mechanism for coolant_flow: `coolant_flow -> tool_temp -> tool_stress -> failure`; weakest link re-discovered in 100% of bootstrap resamples.
>
> Changing **cabinet_fan** produces negligible improvement (+0.0% at a 10% change) even though it is correlated with failure (r = +0.22) - there is no causal path from it to failure.

## Regime 2 (after drift)

- Causal graph: precision 0.895, recall 0.944, F1 **0.919** (correlation baseline F1 0.32, 66 false edges)
- Lever effects, predicted vs true: Pearson r **1.000**, MAE 3.7 pp, direction correct 100% of material levers, best lever predicted `spindle_speed-` / true `spindle_speed-`
- Recommended: **reduce spindle_speed by 7.9%**: predicted -45% (90% CI 44-47%), **actual -51%** on the ground-truth plant
- Plans meeting target on the real plant: 4/4
- Advice quality (true risk change for a 10% move):
    - correlation: `cabinet_fan-` -> failure risk -0%
    - predictive_ml: `feed_rate-` -> failure risk -34%
    - causal_twin: `spindle_speed-` -> failure risk -58%
- Confidence score 97.4; placebo passed; split-half gap 2.8 pp

> Reducing **spindle_speed** by **7.9%** (3157.5 -> 2908.0 rpm) is predicted to cut failure risk from **49.1%** to **26.8%** per cycle (-45%, 90% CI 44% to 47%).
>
> Mechanism for spindle_speed: `spindle_speed -> tool_temp -> tool_stress -> failure` (+4 weaker parallel paths); weakest link re-discovered in 100% of bootstrap resamples.
>
> Changing **cabinet_fan** produces negligible improvement (+0.0% at a 10% change) even though it is correlated with failure (r = +0.64) - there is no causal path from it to failure.

## Causal drift detection (CUSUM on structural-equation residuals)

- change point minute 14000, alarm at 14013 (delay 13 min), broken equation `tool_temp`, persistent shift -0.69 sigma

## Rolling-window effect alerts

- minute 10000: medium ['EFFECT'] best lever feed_rate-10% -> feed_rate-10%
- minute 12000: medium ['EFFECT'] best lever feed_rate-10% -> feed_rate-10%
- minute 18000: high ['EFFECT', 'POLICY'] best lever feed_rate-10% -> spindle_speed-10%