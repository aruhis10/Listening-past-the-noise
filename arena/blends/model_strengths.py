"""Where is each model strong? Per-class and per-audio-group MAP@3 on the 434 verified OOF clips."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, "arena/sandbox"); import kit
ids = pd.read_csv("arena/oof/ids.csv"); y = ids.label.map(kit.CIDX).values
M = ["A", "B", "D", "F", "F_trim", "F_pcen", "F_ev", "F_trim_hit", "S", "W", "K", "G_w0.3"]
def ap(P): t = kit.top3(P); return sum((t[:, k] == y) / (k + 1) for k in range(3))
AP = pd.DataFrame({m: ap(np.load(f"arena/oof/{m}.npy")) for m in M}); AP["label"] = ids.label
L = lambda n: np.log(np.clip(np.load(f"arena/oof/{n}.npy"), 1e-6, 1))
for nm, s in [("v03", {"B": .33, "A": .11, "F": .56}), ("v05", {"B": .33, "A": .11, "F_trim": .56})]:
    AP[nm] = ap(np.exp(sum(w * L(n) for n, w in s.items())))
pr = pd.read_csv("arena/diag/clip_props.csv").set_index("id").loc[ids.id].reset_index()
print("overall:", AP.drop(columns="label").mean().round(4).to_string().replace("\n", " | "))
pc = AP.groupby("label").mean()
print("\n=== per-class MAP@3 (classes where models differ most) ===")
spread = pc[M].max(1) - pc[M].min(1)
print(pc.loc[spread.sort_values(ascending=False).index[:20], ["A", "B", "D", "F", "F_trim", "F_pcen", "S", "W", "G_w0.3", "v03"]].round(2).to_string())
print("\nbest base model per class (count of classes it wins outright or ties):")
win = pc[["A", "B", "F", "F_trim", "F_pcen", "G_w0.3"]]
print((win.eq(win.max(1), axis=0)).sum().to_string())
groups = {"band-limited (<8k)": pr.bw_hz < 8000, "full-band": pr.bw_hz >= 8000, "short <1.7s": pr.dur < 1.7, "long >7s": pr.dur > 7,
          "sparse (active<.5)": pr.active_frac < .5, "dense (active>.9)": pr.active_frac > .9, "tonal (flat<.08)": pr.flatness < .08,
          "noisy (flat>.25)": pr.flatness > .25, "many onsets >3.7/s": pr.onsets_ps > 3.7}
print("\n=== per audio-group MAP@3 ===")
print(pd.DataFrame({g: AP[m.values][M + ["v03", "v05"]].mean() for g, m in groups.items()}).T.assign(n=[m.sum() for m in groups.values()]).round(3).to_string())
# complementarity: where B is right and F wrong, and vice versa
top1 = {m: kit.top3(np.load(f"arena/oof/{m}.npy"))[:, 0] == y for m in ["A", "B", "F", "F_trim", "F_pcen", "G_w0.3"]}
print("\n=== top-1 complementarity: row model right & column model wrong (count of clips) ===")
print(pd.DataFrame({c: {r: int((top1[r] & ~top1[c]).sum()) for r in top1} for c in top1}).to_string())
print("oracle (any of A,B,F_trim,F_pcen,G right at top1):", np.mean(np.any([top1[m] for m in ["A","B","F_trim","F_pcen","G_w0.3"]], 0)).round(3),
      " v05 top1:", np.mean(kit.top3(np.exp(.33*L("B")+.11*L("A")+.56*L("F_trim")))[:, 0] == y).round(3))
