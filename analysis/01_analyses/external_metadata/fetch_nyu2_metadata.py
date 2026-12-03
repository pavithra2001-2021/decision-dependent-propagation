"""Download the NYU_2 session files from the public INDI bucket, verify their checksums and restore the metadata columns of the derived tables."""
import hashlib
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent / "nyu2"
ANALYSES = HERE.parents[1]
ROOT = HERE.parents[3]
BUCKET = "https://fcp-indi.s3.amazonaws.com/"
OUT = HERE / "sessions"
TABLES = [
    (ROOT / "results/confirmation_participants.csv.gz", [("y", 4, "ses-1", "sex")]),
    (ANALYSES / "model_families/results/participants.csv.gz", [("y", 1, "ses-1", "sex"), ("age", 2, "ses-1", "age_at_scan_1")]),
    (ANALYSES / "cpm_transfer/results/participants.csv.gz", [("y", 1, "ses-1", "sex"), ("age", 2, "ses-1", "age_at_scan_1")]),
    (ANALYSES / "second_session/results/participants.csv",
     [("age", 8, "ses-1", "age_at_scan_1"), ("retest_duration", 9, "ses-2", "retest_duration"),
      ("retest_units", 10, "ses-2", "retest_units"), ("preceding", 11, "ses-2", "preceding_condition")]),
]


def get(url, attempts=5):
    for k in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except OSError:
            if k == attempts - 1:
                raise
            time.sleep(5)


def download():
    OUT.mkdir(exist_ok=True)
    rows = [line.split() for line in (HERE / "sessions_listing.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    for k, (key, md5) in enumerate(rows, 1):
        target = OUT / key.rsplit("/", 1)[1]
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == md5:
            continue
        data = get(BUCKET + key)
        if hashlib.md5(data).hexdigest() != md5:
            raise ValueError(f"checksum mismatch: {key}")
        target.write_bytes(data)
        if k % 25 == 0:
            print(f"{k}/{len(rows)}")
    print(f"{len(rows)} session files ready in {OUT.name}/")


def lookup(pid, session, field):
    t = pd.read_csv(OUT / f"sub-{str(pid).replace('sub-', '')}_sessions.tsv", sep="\t", dtype=str)
    value = t[t.session_id == session].iloc[0][field]
    if field == "sex":
        return {"female": "1", "male": "0"}[value]
    return str(float(value)) if field == "age_at_scan_1" else value


def restore():
    for path, columns in TABLES:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        added = []
        for name, position, session, field in columns:
            if name not in table.columns:
                table.insert(position, name, [lookup(p, session, field) for p in table.pid])
                added.append(name)
        if added:
            table.to_csv(path, index=False, compression="gzip" if path.suffix == ".gz" else None, lineterminator="\n")
        print(f"{path.name}: {', '.join(added) + ' added' if added else 'complete'}")


if __name__ == "__main__":
    download()
    restore()
