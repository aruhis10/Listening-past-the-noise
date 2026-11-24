import os, sys
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np
from exp import *
X = dclip()
o1 = np.zeros((len(ver_idx), 41)); o2 = np.zeros_like(o1)
for f, (_, te) in enumerate(FOLDS):
    is_te = np.zeros(len(df), bool); is_te[ver_idx[te]] = True
    tr = ~is_te
    sc = StandardScaler().fit(X[tr]); A = np.clip(sc.transform(X[tr]), -6, 6); B = np.clip(sc.transform(X[is_te]), -6, 6)
    # order of B rows = sorted ver_idx[te]; ver_idx[te] is already ascending
    ytr = y_all[tr]; vtr = v_all[tr]
    lr = LogisticRegression(C=0.05, max_iter=2000).fit(A, ytr, sample_weight=np.where(vtr, 1, 0.05))
    o1[te] = lr.predict_proba(B)
    lda = LinearDiscriminantAnalysis(solver='eigen', shrinkage=0.3, n_components=40).fit(A, ytr)
    Z = lda.transform(A); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Zb = lda.transform(B); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True)
    o2[te] = knn_proba(Z, ytr, np.where(vtr, 1, 0.03), Zb)
    print(f, flush=True)
np.save(os.path.join(H, 'oofx', 'D_lr.npy'), o1); np.save(os.path.join(H, 'oofx', 'D_knn.npy'), o2)
report({'D_lr': o1, 'D_knn': o2, 'D': (o1 + o2) / 2})
