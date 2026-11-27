"""Generate a tiny fake dataset with the competition's layout, for smoke tests.

Classes are tones/noise bursts; checked labels are clean and balanced,
unchecked labels are uneven per class with ~30% noise, test prior is skewed.
"""
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
rng = np.random.default_rng(0)
SR, C = 16000, 8
os.makedirs(f"{out}/audio/train", exist_ok=True)
os.makedirs(f"{out}/audio/test", exist_ok=True)
labels = [f"C{i:02d}" for i in range(1, C + 1)]


def clip(k):
    dur = rng.uniform(0.8, 2.5)
    t = np.arange(int(SR * dur)) / SR
    f0 = 150 * (1.35 ** k) * rng.uniform(0.95, 1.05)
    if k % 3 == 0:
        x = rng.normal(0, 0.3, len(t)) * (np.sin(2 * np.pi * (k + 1) * t) > 0)
    else:
        x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3))
    x = x * np.exp(-t * rng.uniform(0.2, 2.0)) + rng.normal(0, 0.15, len(t))
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


rows, n = [], 0
for k in range(C):
    for _ in range(10):  # checked, balanced
        rows.append((f"tr{n:05d}", labels[k], 1, k)); n += 1
    for _ in range(int(rng.integers(20, 60))):  # unchecked, uneven, noisy
        obs = k if rng.random() > 0.3 else int(rng.integers(C))
        rows.append((f"tr{n:05d}", labels[obs], 0, k)); n += 1
for rid, _, _, k in rows:
    sf.write(f"{out}/audio/train/{rid}.wav", clip(k), SR, subtype="PCM_16")
pd.DataFrame([r[:3] for r in rows], columns=["id", "label", "checked"]).to_csv(
    f"{out}/train.csv", index=False)

prior = rng.dirichlet(np.ones(C) * 2)
test_k = rng.choice(C, size=120, p=prior)
ids = [f"te{i:05d}" for i in range(len(test_k))]
for rid, k in zip(ids, test_k):
    sf.write(f"{out}/audio/test/{rid}.wav", clip(k), SR, subtype="PCM_16")
pd.DataFrame({"id": ids}).to_csv(f"{out}/test.csv", index=False)
pd.DataFrame({"id": ids, "label": "C01 C02 C03"}).to_csv(f"{out}/sample_submission.csv", index=False)
pd.DataFrame({"id": ids, "label": [labels[k] for k in test_k]}).to_csv(f"{out}/test_truth.csv", index=False)
print(f"wrote {len(rows)} train / {len(ids)} test clips to {out}")
