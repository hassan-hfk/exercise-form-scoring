"""Summary chart from results/*/test_results_level1.csv (held-out QEVD test clips)."""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = []
for sub in ("v5_1_squat_pushup_lunge", "v6_jump_rope_plank"):
    rows += list(csv.DictReader(open(ROOT / "results" / sub / "test_results_level1.csv")))
ex = [r["exercise"] for r in rows]
auc = [float(r["gru_correct_AUC"]) for r in rows]
bal = [float(r["fused_no_cnn_balanced_acc"]) for r in rows]
caught = [float(r["fused_no_cnn_incorrect_caught"]) for r in rows]
fig, ax = plt.subplots(figsize=(9, 3.8), dpi=130); w = 0.27; x = range(len(ex))
for k, (v, lab, c) in enumerate([(auc, "BiGRU 'clean rep' AUC", "#4c7bd9"), (bal, "fused balanced accuracy (rules + GRU)", "#1f9e77"), (caught, "faulty reps caught (fused)", "#d9822b")]):
    ax.bar([i + (k - 1) * w for i in x], v, w, label=lab, color=c)
    for i, val in enumerate(v): ax.text(i + (k - 1) * w, val + 0.01, f"{val:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(list(x), ex); ax.set_ylim(0, 1.12); ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center")
ax.set_title("Held-out test clips per exercise (QEVD)"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(ROOT / "docs" / "images" / "test_results_by_exercise.png"); print("ok")
