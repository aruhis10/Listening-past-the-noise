"""Paired-difference SDs for go/no-go, weak-class durations."""
import os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "arena", "sandbox")); import kit
O = os.path.join(R, "arena", "oof"); ids = pd.read_csv(os.path.join(O, "ids.csv")); lab = ids.label.values; N=len(lab)
P = {n: np.load(os.path.join(O, n + ".npy")) for n in "A B D F S W".split()}
def logb(ws):
    L = sum(w*np.log(np.clip(P[n],1e-6,1)) for n,w in ws.items()); L=np.exp(L-L.max(1,keepdims=True)); return L/L.sum(1,keepdims=True)
P["v03"]=logb({"B":.33,"A":.11,"F":.56}); P["v02"]=logb({"D":.31,"B":.47,"A":.22})
w=kit.prior_weights(lab); rng=np.random.default_rng(0)
for a,b in [("F","v03"),("D","F"),("v02","v03"),("F","S")]:
    d=kit.map3_per(lab,P[b])-kit.map3_per(lab,P[a]); g1=[];g2=[]
    for _ in range(2000):
        i=rng.integers(0,N,N); g1.append(d[i].mean()); g2.append((d[i]*w[i]).sum()/w[i].sum())
    print(f"{b}-{a}: plain {d.mean():+.4f} (sd {np.std(g1):.4f}) | prior {(d*w).sum()/w.sum():+.4f} (sd {np.std(g2):.4f})")
s=kit.map3_per(lab,P["F"]); print("single-model OOF sd: plain %.4f"%(s.std()/np.sqrt(N)))
cf=pd.read_csv(os.path.join(R,"arena","sandbox","features","clip_features.csv"),usecols=["id","duration"]).set_index("id")
tr=kit.load_train(); tr["dur"]=cf.loc[tr.id].duration.values
med=tr.groupby("label").dur.median(); vmed=tr[tr.checked==1].groupby("label").dur.median()
pc=pd.DataFrame({"y":lab,"s":s}).groupby("y").s.mean()
print(pd.DataFrame({"mapF":pc,"med_dur_all":med,"med_dur_ver":vmed}).sort_values("mapF").head(8).round(2).to_string())
print("corr(per-class MAP, log median dur): %.2f"%np.corrcoef(pc.values,np.log(med.loc[pc.index].values))[0,1])
