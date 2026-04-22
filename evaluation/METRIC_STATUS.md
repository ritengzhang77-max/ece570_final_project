# Metric Status (updated 2026-04-09)

## Systematic Training Groups

| Group | SAEs | Settings |
|-------|------|----------|
| gpt2/linear | 160 | 4k(40), 8k(40), 16k(40), 32k(40) — matryoshka NOT trained yet |
| gpt2/nonlinear | 160 | 2layer_4k(40), 2layer_8k(40), 3layer_4k(40), 3layer_8k(40) — matryoshka NOT trained yet |
| gpt2/resnet | 160 | 2layer_4k(40), 2layer_8k(40), 3layer_4k(40), 3layer_8k(40) — matryoshka NOT trained yet |
| clip/linear | 30 | 4k(15), 16k(15) — includes 6 matryoshka |
| clip/resnet | 30 | 2layer_4k(15), 2layer_8k(15) — includes 6 matryoshka |

## Metric Availability

`DONE` = all SAEs complete, `---` = not started, `N/M` = partial

| Group | 1-3 Final | 4a DAME | 4b MS-LLM | 4c MS-Vis | 5 Redun | 6 FP/FN | 7 Geom | 8 Angle | 9 MeanDir | 10 AbsSplit | 11 Comp |
|-------|-----------|---------|-----------|-----------|---------|---------|--------|---------|-----------|-------------|---------|
| gpt2/linear | 160/160 | 0/160* | --- | --- | --- | 160/160 | --- | --- | --- | --- | --- |
| gpt2/nonlinear | 160/160 | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2/resnet | 160/160 | 80/160 | --- | --- | --- | 160/160 | --- | --- | --- | --- | --- |
| clip/linear | --- | --- | --- | 30/30 | --- | --- | --- | --- | --- | --- | --- |
| clip/resnet | --- | --- | --- | 30/30 | --- | --- | --- | --- | --- | --- | --- |

## Notes

- **Metrics 1-3** (EV, L0, Dead Features): Auto-saved in `final_metrics.json` during GPT-2 training (SAELens). CLIP uses `dictionary_learning` — no `final_metrics.json`. Would need separate compute.
- **Metric 4a (DAME)**: Currently running on gpt2/linear (cuda:0), SAE 1/160. ~93 hrs remaining. gpt2/resnet has 80/160 (2layer done, 3layer not started).
- **Metric 4c (MS-Vis)**: clip/resnet DONE (30/30). Vectorized version runs in ~2s/SAE. clip/linear not yet run.
- **Metric 6 (FP/FN)**: Done for gpt2/linear and gpt2/resnet (160 each).
- **CLIP evaluations**: Only MS-Vis is applicable. Metrics 5-11 are GPT-2 specific (need HookedTransformer). DAME needs Mistral-7B + text data. MS-Vis uses DINO embeddings + SAE activations.
- **GPT-2 matryoshka training**: All 3 runners have matryoshka planned but none trained yet.

## Currently Running

- **DAME gpt2/linear** on cuda:0 (PID 2926) — SAE 1/160, ~93 hrs remaining
- **cuda:1, cuda:2, cuda:3** — FREE
