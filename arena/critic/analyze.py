"""Critic analyses on OOF files only (no training). Usage: python arena/critic/analyze.py"""
import os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "arena", "sandbox")); import kit
O = os.path.join(R, "arena", "oof")
ids = pd.read_csv(os.path.join(O, "ids.csv")); lab = ids.label.values
y = np.array([kit.CIDX[l] for l in lab]); N = len(y)
tr = kit.load_train(); wpr = kit.prior_weights(lab)
P = {n: np.load(os.path.join(O, n + ".npy")) for n in "A B D F S W".split()}
def per(p): return kit.map3_per(lab, p)
def sc(p):
    s = per(p); return s.mean(), (s*wpr).sum()/wpr.sum()
def logb(ws):
    L = sum(w*np.log(np.clip(P[n],1e-6,1)) for n,w in ws.items()); L = np.exp(L-L.max(1,keepdims=True)); return L/L.sum(1,keepdims=True)
P["v02"] = logb({"D":.31,"B":.47,"A":.22}); P["v03"] = logb({"B":.33,"A":.11,"F":.56})
print("== 1. models: plain / prior / top1 / top3-coverage / mean max-prob")
for n,p in P.items():
    a,b = sc(p); t3 = kit.top3(p)
    print(f"{n:4s} {a:.4f} {b:.4f} top1={np.mean(t3[:,0]==y):.3f} top3cov={np.mean((t3==y[:,None]).any(1)):.3f} conf={p.max(1).mean():.3f}")
print("ESS of prior weights:", round(wpr.sum()**2/(wpr**2).sum(),1), "of", N)

print("\n== 2. LB-noise: v02 vs v03 on OOF")
d = per(P["v03"]) - per(P["v02"])
print("top1 disagree rate OOF:", np.mean(kit.top3(P['v02'])[:,0]!=kit.top3(P['v03'])[:,0]).round(3), "(test: 121/1592=%.3f)"%(121/1592))
print("frac clips with nonzero per-clip diff:", np.mean(d!=0).round(3), "sd(d)=%.3f"%d.std())
# scale per-clip diff sd to test disagreement level: fraction nonzero on test approx proportional
rng = np.random.default_rng(0)
for f in (0.2,0.3,0.5):
    n = int(f*1592)
    print(f"public {f:.0%} (n={n}): SD(mean diff)={d.std()/np.sqrt(n)*np.sqrt(1-f):.4f}  SD single score={per(P['v03']).std()/np.sqrt(n)*np.sqrt(1-f):.4f}")
# tie probability at 4 decimals, bootstrap from OOF per-clip diffs
for f in (0.2,0.3,0.5):
    n=int(f*1592); idx=rng.integers(0,N,(20000,n)); m=d[idx].mean(1)
    print(f"  P(|diff|<0.00005, i.e. identical 4dp) public {f:.0%}: {np.mean(np.abs(m)<5e-5):.3f}; P(exact 0): {np.mean(m==0):.3f}")

print("\n== 3. per-class MAP@3 of F (sorted), n verified, top confusions")
pF = per(P["F"]); t3F = kit.top3(P["F"])
dfc = pd.DataFrame({"y":lab,"s":pF,"pred":[kit.CLASSES[i] for i in t3F[:,0]]})
cs = dfc.groupby("y").s.agg(["mean","count"]).sort_values("mean")
print(cs.head(12).round(3).T.to_string()); print("best:", cs.tail(6).round(3).T.to_string())
conf = dfc[dfc.y!=dfc.pred].groupby(["y","pred"]).size().sort_values(ascending=False)
print("top confusions (true->pred):", conf.head(12).to_dict())
print("errors spread: %d distinct pairs among %d top1 errors" % (len(conf), conf.sum()))

print("\n== 4. per-duration MAP@3 (F, v03, D)")
cf = pd.read_csv(os.path.join(R,"arena","sandbox","features","clip_features.csv"), usecols=["id","duration"]).set_index("id")
dur = cf.loc[ids.id].duration.values
bins = [0,1,2,4,8,16,40]; b = pd.cut(dur,bins)
out = pd.DataFrame({"bin":b,"F":pF,"v03":per(P["v03"]),"D":per(P["D"]),"w":wpr}).groupby("bin",observed=True).agg(n=("F","size"),F=("F","mean"),v03=("v03","mean"),D=("D","mean"))
print(out.round(3).to_string())
print("verified-eval median dur %.2f; sandbox all median %.2f" % (np.median(dur), cf.duration.median()))

print("\n== 5. prior / label-shift adjustment at inference")
cls = kit.CLASSES
cnt_all = tr.label.value_counts().reindex(cls).fillna(0).values
cnt_ver = tr[tr.checked==1].label.value_counts().reindex(cls).fillna(0).values
pi_test = cnt_all/cnt_all.sum()                      # assumed test mix = given-label train mix
pi_ver = cnt_ver/cnt_ver.sum()
# effective training prior of F's LR (w_unv .05) and kNN (w .03): verified weight 1
def eff(w): c = cnt_ver + w*(cnt_all-cnt_ver); return c/c.sum()
pi_lr, pi_knn = eff(.05), eff(.03); pi_eff = (pi_lr+pi_knn)/2
for c in ["C03","C05","C10","C14","C36","C38","C39","C21","C01"]:
    i=kit.CIDX[c]; print(f"  {c}: pi_test={pi_test[i]:.4f} pi_ver={pi_ver[i]:.4f} pi_eff(F)={pi_eff[i]:.4f} ratio test/eff={pi_test[i]/pi_eff[i]:.2f}")
def adj(p, src, tgt, a=1.0):
    q = p*(tgt/src)**a; return q/q.sum(1,keepdims=True)
# NB: in CV the training fold's verified mix equals pi_ver closely, so the OOF eval mix (plain) == pi_ver
for n in ["F","v03","v02","D","B"]:
    row=[f"{n:4s} base {sc(P[n])[0]:.4f}/{sc(P[n])[1]:.4f}"]
    for a in (0.5,1.0):
        q=adj(P[n],pi_eff,pi_test,a); row.append(f"->test a={a}: {sc(q)[0]:.4f}/{sc(q)[1]:.4f}")
    q=adj(P[n],pi_eff,pi_ver,1.0); row.append(f"->ver: {sc(q)[0]:.4f}/{sc(q)[1]:.4f}")
    print("  "+" | ".join(row))
# Saerens EM on a resampled OOF set that mimics test mix (sample by prior weights)
def saerens(p, src, iters=50):
    pi = src.copy()
    for _ in range(iters):
        q = p*(pi/src); q/=q.sum(1,keepdims=True); pi = q.mean(0)
    return q, pi
res=[]
for rep in range(30):
    idx = rng.choice(N, 1592, p=wpr/wpr.sum())
    p = P["v03"][idx]; labs = lab[idx]
    base = kit.map3_per(labs,p).mean()
    fixed = kit.map3_per(labs,adj(p,pi_eff,pi_test)).mean()
    em,_ = saerens(p,pi_eff); emv = kit.map3_per(labs,em).mean()
    res.append((base,fixed,emv))
res=np.array(res); print("  test-mix resample (30x1592, v03): base %.4f | fixed prior adj %.4f (+%.4f) | Saerens-EM %.4f (+%.4f)"%(res[:,0].mean(),res[:,1].mean(),(res[:,1]-res[:,0]).mean(),res[:,2].mean(),(res[:,2]-res[:,0]).mean()))
print("  sd of paired gain across resamples: fixed %.4f, EM %.4f"%((res[:,1]-res[:,0]).std(),(res[:,2]-res[:,0]).std()))

print("\n== 6. calibration / temperature of F (prior-weighted NLL)")
for T in (0.5,0.7,1.0,1.5):
    q = P["F"]**(1/T); q/=q.sum(1,keepdims=True)
    nll = -(np.log(np.clip(q[np.arange(N),y],1e-9,1))*wpr).sum()/wpr.sum()
    print(f"  T={T}: wNLL={nll:.3f}")
ece_bins = np.linspace(0,1,11); conf_ = P["F"].max(1); cor = (P["F"].argmax(1)==y)
print("  reliability (conf bin: mean conf / acc / n):", [(round(conf_[(conf_>=a)&(conf_<b)].mean(),2), round(cor[(conf_>=a)&(conf_<b)].mean(),2), int(((conf_>=a)&(conf_<b)).sum())) for a,b in zip(ece_bins[:-1],ece_bins[1:]) if ((conf_>=a)&(conf_<b)).sum()>5])

print("\n== 7. model diversity: OOF top-1 agreement and oracle")
names=["A","B","D","F","S","W"]
print("  pairwise corr of per-clip MAP:", pd.DataFrame({n:per(P[n]) for n in names}).corr().round(2).to_string())
best = np.max([per(P[n]) for n in names],0); print("  oracle best-of-6 per clip: %.4f; all-6 fail top3: %.3f"%(best.mean(), np.mean(best==0)))
