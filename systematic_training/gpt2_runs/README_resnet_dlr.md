# resnet_dlr: Differential Learning Rate Experiment

Encoder MLP params at `lr/5`, everything else at full `lr`.
Goal: stabilize resnet encoder training at high sparsity.

## Result: Did not work as hoped
- Prevents collapse (fewer dead features) but doesn't improve EV-vs-L0 tradeoff
- Only 4/34 runs better in both EV and L0 simultaneously
- Killed at 34/160 runs (2layer_4k: 30, 2layer_8k: 4)
- See `/doc/4.13` for full analysis

## Bug
Original regex missed gated params (`W_gate_*` vs `W_enc_*`). Fixed but 10 gated runs wasted.
