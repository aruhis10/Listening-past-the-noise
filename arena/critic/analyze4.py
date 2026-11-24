"""Duration confound: verified clips whose duration is atypical for their class's NOISY rows -> worse OOF?"""
import os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "arena", "sandbox")); import kit
O = os.path.join(R, "arena", "oof"); ids = pd.read_csv(os.path.join(O, "ids.csv")); lab = ids.label.values
cf=pd.read_csv(os.path.join(R,"arena","sandbox","features","clip_features.csv"),usecols=["id","duration"]).set_index("id")
tr=kit.load_train(); tr["ld"]=np.log(cf.loc[tr.id].duration.values)
nz=tr[tr.checked==0]; mu=nz.groupby("label").ld.mean(); sd=nz.groupby("label").ld.std()
ld=np.log(cf.loc[ids.id].duration.values); z=(ld-mu.loc[lab].values)/sd.loc[lab].values
s=kit.map3_per(lab,np.load(os.path.join(O,"F.npy")))
b=pd.cut(np.abs(z),[0,0.5,1,1.5,2,10])
print(pd.DataFrame({"b":b,"s":s}).groupby("b",observed=True).s.agg(["size","mean"]).round(3).to_string())
print("corr(|z|, MAP) = %.3f"%np.corrcoef(np.abs(z),s)[0,1])
v=tr[tr.checked==1]; vm=v.groupby("label").ld.mean()
print("per-class |mean log-dur verified - noisy| : median %.2f, max %.2f (%s); classes with gap>0.7 (x2): %d"%((vm-mu).abs().median(),(vm-mu).abs().max(),(vm-mu).abs().idxmax(),((vm-mu).abs()>0.7).sum()))
print("overall mean log-dur verified %.2f vs noisy %.2f"%(v.ld.mean(),nz.ld.mean()))
