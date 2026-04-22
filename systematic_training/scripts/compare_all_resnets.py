import json
from pathlib import Path

BASE = Path("/data/gavin/sae_aiu_post/training_results/clip")
configs_4k = [
    ("top_k k=10", "top_k_L23_4k_k10", "resnet_top_k_L23_2layer_4k_k10"),
    ("top_k k=20", "top_k_L23_4k_k20", "resnet_top_k_L23_2layer_4k_k20"),
    ("top_k k=50", "top_k_L23_4k_k50", "resnet_top_k_L23_2layer_4k_k50"),
    ("std l1=0.01", "standard_L23_4k_l1_penalty0.01", "resnet_standard_L23_2layer_4k_l1_penalty0.01"),
    ("std l1=0.05", "standard_L23_4k_l1_penalty0.05", "resnet_standard_L23_2layer_4k_l1_penalty0.05"),
    ("std l1=0.1",  "standard_L23_4k_l1_penalty0.1",  "resnet_standard_L23_2layer_4k_l1_penalty0.1"),
    ("mat_topk k=10", "matryoshka_topk_L23_4k_k10", "resnet_matryoshka_topk_L23_2layer_4k_k10"),
    ("mat_topk k=20", "matryoshka_topk_L23_4k_k20", "resnet_matryoshka_topk_L23_2layer_4k_k20"),
    ("mat_topk k=50", "matryoshka_topk_L23_4k_k50", "resnet_matryoshka_topk_L23_2layer_4k_k50"),
    ("gated 0.01", "gated_L23_4k_l1_penalty0.01", "resnet_gated_L23_2layer_4k_l1_penalty0.01"),
    ("gated 0.05", "gated_L23_4k_l1_penalty0.05", "resnet_gated_L23_2layer_4k_l1_penalty0.05"),
    ("gated 0.1",  "gated_L23_4k_l1_penalty0.1",  "resnet_gated_L23_2layer_4k_l1_penalty0.1"),
    ("jumprelu 0.05", "jumprelu_L23_4k_sparsity_penalty0.05", "resnet_jumprelu_L23_2layer_4k_sparsity_penalty0.05"),
    ("jumprelu 0.1",  "jumprelu_L23_4k_sparsity_penalty0.1",  "resnet_jumprelu_L23_2layer_4k_sparsity_penalty0.1"),
    ("jumprelu 0.2",  "jumprelu_L23_4k_sparsity_penalty0.2",  "resnet_jumprelu_L23_2layer_4k_sparsity_penalty0.2"),
]

def load(p):
    fm = p / "final_metrics.json"
    if not fm.exists(): return None
    return json.loads(fm.read_text())

def f(m):
    if m is None: return "     --              "
    ev = m.get("explained_variance") or 0
    l0 = m.get("l0") or 0
    df = m.get("dead_features") or 0
    return f"EV={ev:.3f} L0={l0:6.1f} dead={df:5d}"

print(f"{'config':<18} | {'linear':<27} | {'resnet':<27} | {'resnet_relu':<27} | {'resnet_ln_relu':<27}")
print("-"*135)
for label, lin_n, res_n in configs_4k:
    m_lin = load(BASE / "linear/4k/checkpoints" / lin_n)
    m_res = load(BASE / "resnet/2layer_4k/checkpoints" / res_n)
    m_rr  = load(BASE / "resnet_relu/2layer_4k/checkpoints" / res_n.replace("resnet_", "resnet_relu_"))
    m_lnr = load(BASE / "resnet_ln_relu/2layer_4k/checkpoints" / res_n.replace("resnet_", "resnet_ln_relu_"))
    print(f"{label:<18} | {f(m_lin):<27} | {f(m_res):<27} | {f(m_rr):<27} | {f(m_lnr):<27}")
