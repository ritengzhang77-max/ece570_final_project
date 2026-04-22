import json
from pathlib import Path

LIN_ROOT = Path("/data/gavin/sae_aiu_post/training_results/clip/linear/16k/checkpoints")
RES_ROOT = Path(
    "/data/gavin/sae_aiu_post/training_results/clip/resnet/2layer_8k/checkpoints"
)

CONFIGS = [
    ("gated", "l1_penalty0.01"),
    ("gated", "l1_penalty0.05"),
    ("gated", "l1_penalty0.1"),
    ("jumprelu", "sparsity_penalty0.05"),
    ("jumprelu", "sparsity_penalty0.1"),
    ("jumprelu", "sparsity_penalty0.2"),
    ("matryoshka_topk", "k10"),
    ("matryoshka_topk", "k20"),
    ("matryoshka_topk", "k50"),
    ("standard", "l1_penalty0.01"),
    ("standard", "l1_penalty0.05"),
    ("standard", "l1_penalty0.1"),
    ("top_k", "k10"),
    ("top_k", "k20"),
    ("top_k", "k50"),
]


def load_json(p: Path):
    return json.load(open(p)) if p.exists() else {}


def row(arch, sparsity, lin_dir, res_dir):
    rec_l = load_json(lin_dir / "core.json").get("reconstruction", {}) or load_json(
        lin_dir / "final_metrics.json"
    )
    rec_r = load_json(res_dir / "core.json").get("reconstruction", {}) or load_json(
        res_dir / "final_metrics.json"
    )
    fp_l = load_json(lin_dir / "fp_fn.json")
    fp_r = load_json(res_dir / "fp_fn.json")
    ms_l = load_json(lin_dir / "ms_score_vision.json")
    ms_r = load_json(res_dir / "ms_score_vision.json")
    return {
        "arch": arch,
        "sparsity": sparsity,
        "l0_lin": rec_l.get("l0"),
        "ev_lin": rec_l.get("explained_variance"),
        "fp_lin": fp_l.get("fp_rate"),
        "ms_lin": ms_l.get("top25_mean_score"),
        "l0_res": rec_r.get("l0"),
        "ev_res": rec_r.get("explained_variance"),
        "fp_res": fp_r.get("fp_rate"),
        "ms_res": ms_r.get("top25_mean_score"),
    }


def fmt(v, w=6, p=3):
    if v is None:
        return "  n/a"
    try:
        return f"{float(v):>{w}.{p}f}"
    except:
        return "  err"


rows = []
for arch, sp in CONFIGS:
    lin_dir = LIN_ROOT / f"{arch}_L23_16k_{sp}"
    res_name = f"resnet_{arch}_L23_2layer_8k_{sp}"
    res_dir = RES_ROOT / res_name
    if not lin_dir.exists():
        print(f"[miss linear] {lin_dir.name}")
        continue
    if not res_dir.exists():
        print(f"[miss resnet] {res_dir.name}")
        continue
    rows.append(row(arch, sp, lin_dir, res_dir))

hdr = f"{'arch':<16} {'sparsity':<22} | {'L0 lin16k':>10} {'EV lin':>8} {'fp lin':>8} {'MS lin':>8} | {'L0 res8k':>10} {'EV res':>8} {'fp res':>8} {'MS res':>8}"
print("\n" + hdr)
print("-" * len(hdr))
for r in rows:
    print(
        f"{r['arch']:<16} {r['sparsity']:<22} | "
        f"{fmt(r['l0_lin'], 10, 2)} {fmt(r['ev_lin'], 8, 3)} {fmt(r['fp_lin'], 8, 3)} {fmt(r['ms_lin'], 8, 3)} | "
        f"{fmt(r['l0_res'], 10, 2)} {fmt(r['ev_res'], 8, 3)} {fmt(r['fp_res'], 8, 3)} {fmt(r['ms_res'], 8, 3)}"
    )


# Per-metric verdict (RES better vs LIN better) — directionality:
#   L0 lower = better; EV higher = better; fp lower = better; MS higher = better.
def win(r, metric, higher_better):
    a, b = r[f"{metric}_lin"], r[f"{metric}_res"]
    if a is None or b is None:
        return "?"
    if a == b:
        return "="
    res_wins = (b > a) if higher_better else (b < a)
    return "RES" if res_wins else "LIN"


print("\n--- per-metric verdict ---")
print(f"{'arch':<16} {'sparsity':<22} | {'L0':>4} {'EV':>4} {'fp':>4} {'MS':>4}")
for r in rows:
    v_l0 = win(r, "l0", higher_better=False)
    v_ev = win(r, "ev", higher_better=True)
    v_fp = win(r, "fp", higher_better=False)
    v_ms = win(r, "ms", higher_better=True)
    print(
        f"{r['arch']:<16} {r['sparsity']:<22} | {v_l0:>4} {v_ev:>4} {v_fp:>4} {v_ms:>4}"
    )

from collections import Counter

for m in ("l0", "ev", "fp", "ms"):
    hb = m in ("ev", "ms")
    c = Counter(win(r, m, hb) for r in rows)
    print(
        f"  {m}: RES={c.get('RES', 0)}  LIN={c.get('LIN', 0)}  tie/missing={c.get('=', 0) + c.get('?', 0)}"
    )
