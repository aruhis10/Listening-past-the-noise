"""Bundle the course deliverables:
<NAME>.zip
  <NAME>/
    Project_4/
      Final_Code.ipynb
      Inference_Test.csv
      Project_Report.pdf
"""
import os
import sys
import zipfile

import pandas as pd

name, notebook, csv, pdf, data_dir, out_zip = sys.argv[1:7]

# the CSV must follow the Kaggle submission format
ss = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"), dtype={"id": str})
df = pd.read_csv(csv, dtype={"id": str})
CL = {f"C{i:02d}" for i in range(1, 42)}
assert list(df.columns) == list(ss.columns) == ["id", "label"]
assert len(df) == len(ss) == 1592 and list(df["id"]) == list(ss["id"])
assert df["label"].map(lambda s: len(s.split()) == 3 and len(set(s.split())) == 3 and set(s.split()) <= CL).all()

files = {"Final_Code.ipynb": notebook, "Inference_Test.csv": csv, "Project_Report.pdf": pdf}
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, src in files.items():
        z.write(src, f"{name}/Project_4/{arc}")
with zipfile.ZipFile(out_zip) as z:
    for i in z.infolist():
        print(f"{i.filename:70s} {i.file_size / 1024:8.1f} KB")
    assert z.testzip() is None
print(f"{out_zip}: {os.path.getsize(out_zip) / 1024:.0f} KB, CSV format checked against sample_submission.csv")
