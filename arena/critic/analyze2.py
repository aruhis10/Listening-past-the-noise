"""Follow-ups: uniform-mix metric, calibrated EM, paired bootstrap of prior adjustment, blend-weight flatness."""
import os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "arena", "sandbox")); import kit
O = os.path.join(R, "arena", "oof"); ids = pd.read_csv(os.path.join(O, "ids.csv")); lab = ids.label.values
y = np.array([kit.CIDX[l] for l in lab]); N=len(y); tr = kit.load_train(); cls=kit.CLASSES
P = {n: np.load(os.path.join(O, n + ".npy")) for n in "A B D F S W".split()}
def logb(ws):
    L = sum(w*np.log(np.clip(P[n],1e-6,1)) for n,w in ws.items()); L=np.exp(L-L.max(1,keepdims=True)); return L/L.sum(1,keepdims=True)
P["v02"]=logb({"D":.31,"B":.47,"A":.22}); P["v03"]=logb({"B":.33,"A":.11,"F":.56})
cnt_all=tr.label.value_counts().reindex(cls).values.astype(float); cnt_ver=tr[tr.checked==1].label.value_counts().reindex(cls).values.astype(float)
pi_test=cnt_all/cnt_all.sum(); pi_ver=cnt_ver/cnt_ver.sum(); pi_uni=np.ones(41)/41
def eff(w): c=cnt_ver*0.8+w*(cnt_all-cnt_ver); return c/c.sum()   # 0.8: CV training fold holds 4/5 of verified
pi_eff=(eff(.05)+eff(.03))/2
emp=pd.Series(lab).value_counts(normalize=True)
def wfor(pi): return pi[y]/emp.loc[lab].values
W={"plain":np.ones(N),"trainmix":wfor(pi_test),"uniform":wfor(pi_uni)}
def S(p): s=kit.map3_per(lab,p); return {k:(s*w).sum()/w.sum() for k,w in W.items()}
def adj(p,src,tgt,a): q=p*(tgt/src)**a; return q/q.sum(1,keepdims=True)
print("== metric under 3 assumed test mixes (plain=verified mix, trainmix, uniform)")
for n in ["F","S","v02","v03"]:
    print(f"{n:4s}", {k:round(v,4) for k,v in S(P[n]).items()})
print("\n== prior adjustment grid for F and v03: target x exponent a -> (plain, trainmix, uniform)")
for n in ["F","v03"]:
    for tname,t in [("trainmix",pi_test),("uniform",pi_uni)]:
        for a in (0.25,0.5,0.75):
            print(f"  {n} ->{tname} a={a}:", {k:round(v,4) for k,v in S(adj(P[n],pi_eff,t,a)).items()})
print("\n== paired bootstrap (2000x) of gain from F -> trainmix a=0.5, scored on trainmix weights")
rng=np.random.default_rng(1); s0=kit.map3_per(lab,P["F"]); s1=kit.map3_per(lab,adj(P["F"],pi_eff,pi_test,.5)); w=W["trainmix"]
g=[]
for _ in range(2000):
    i=rng.integers(0,N,N); g.append(((s1[i]-s0[i])*w[i]).sum()/w[i].sum())
g=np.array(g); print("  mean %.4f sd %.4f P(gain>0) %.2f"%(g.mean(),g.std(),np.mean(g>0)))
print("\n== Saerens EM with temperature-calibrated probs (resample to trainmix, 30x1592)")
def em(p,src,it=100,damp=1.0):
    pi=src.copy()
    for _ in range(it):
        q=p*(pi/src); q/=q.sum(1,keepdims=True); pi=(1-damp)*pi+damp*q.mean(0)
    return q,pi
for T in (1.0,0.7,0.5):
    for src_name,src in [("pi_eff",pi_eff),("mean-pred",None)]:
        res=[]
        for rep in range(30):
            idx=rng.choice(N,1592,p=W["trainmix"]/W["trainmix"].sum()); p=P["F"][idx]**(1/T); p/=p.sum(1,keepdims=True)
            sp = src if src is not None else P["F"].__pow__(1/T).mean(0)/P["F"].__pow__(1/T).mean(0).sum()
            q,pi=em(p,sp); res.append((kit.map3_per(lab[idx],p).mean(),kit.map3_per(lab[idx],q).mean(), np.abs(pi-pi_test).sum()))
        r=np.array(res); print(f"  T={T} src={src_name}: base {r[:,0].mean():.4f} EM {r[:,1].mean():.4f} gain {np.mean(r[:,1]-r[:,0]):+.4f}  L1(pi_est,pi_true)={r[:,2].mean():.3f}")
print("\n== tie probability at 10% public")
d=kit.map3_per(lab,P["v03"])-kit.map3_per(lab,P["v02"])
for f in (0.1,0.15):
    n=int(f*1592); m=d[rng.integers(0,N,(20000,n))].mean(1); print(f"  {f:.0%}: P(|diff|<5e-5)={np.mean(np.abs(m)<5e-5):.3f}  SD={m.std():.4f}")
print("\n== blend-weight flatness: v03-family log blends B/A/F, objective=(plain+trainmix)/2")
best=[]
for wb in np.arange(0,.61,.1):
    for wa in np.arange(0,.31,.1):
        wf=1-wb-wa
        if wf<0: continue
        s=S(logb({"B":wb,"A":wa,"F":wf})); best.append((round(wb,1),round(wa,1),round(wf,1),round((s['plain']+s['trainmix'])/2,4)))
best=sorted(best,key=lambda r:-r[3]); print("  top5:",best[:5]); print("  F alone:",[r for r in best if r[2]==1.0])
print("  range among weights with wf>=0.4:", min(r[3] for r in best if r[2]>=.4), max(r[3] for r in best if r[2]>=.4))
