"""D3 adapter: GPS spoofing receiver dataset (Aissou et al., Mendeley Data V3, doi:10.17632/z7dj3yyzt8.3, CC BY 4.0).

Signal level (8-channel receiver observables), so it keeps its own feature space and model head;
it is NOT mapped to the onboard-telemetry schema. Reuses the CSDE conversion
(src/experiments/prepare_real_gps_dataset.py -> gps_spoofing_processed.csv) and its labelling rule:
label = 1 if any of the 8 Output channels is non-zero.

Rows are consecutive receiver samples, so neighbours are near-duplicates. Units for splitting are
contiguous 1,000-row segments, split chronologically 70/10/20 (as in CSDE, which used 80/20), so no
segment and no neighbourhood straddles two splits.

    python -m data.mendeley --build
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import RAW, write_processed

DS = "mendeley"
SRC = RAW / "gps_spoofing_mendeley" / "gps_spoofing_processed.csv"
SEG = 1000


def build():
    d = pd.read_csv(SRC)
    out_cols = [c for c in d.columns if c.startswith("Output_")]
    y = d[out_cols].ne(0).any(axis=1).astype(np.int8)
    X = d.drop(columns=out_cols)
    seg = np.arange(len(d)) // SEG
    win = X.copy()
    win.insert(0, "onset", np.nan)
    win.insert(0, "label", y.to_numpy())
    win.insert(0, "t_end", np.arange(len(d), dtype=float))
    win.insert(0, "t_start", np.arange(len(d), dtype=float))
    win.insert(0, "flight_id", [f"seg{s:04d}" for s in seg])
    flights = (win.groupby("flight_id").agg(n_windows=("label", "size"), pos=("label", "mean")).reset_index())
    flights["class"] = np.where(flights["pos"] > 0, "contains_spoofing", "authentic_only")
    flights["flight_label"] = (flights["pos"] > 0).astype(int)
    flights["duration_s"] = np.nan  # rows are receiver epochs, not seconds
    ids = flights["flight_id"].tolist()
    n = len(ids)
    a, b = int(round(0.7 * n)), int(round(0.8 * n))
    splits = {"train": ids[:a], "val": ids[a:b], "test": ids[b:],
              "method": f"chronological by contiguous {SEG}-row segments, 70/10/20 (no shuffling)"}
    card = {
        "Dataset": "A DATASET for GPS Spoofing Detection on Unmanned Aerial System (Aissou et al.), Mendeley Data V3",
        "DOI": "10.17632/z7dj3yyzt8.3",
        "Licence": "CC BY 4.0",
        "Raw file": "GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx -> gps_spoofing_processed.csv (CSDE converter)",
        "Feature space": f"{X.shape[1]} receiver features (13 groups x 8 channels); separate model head",
        "Label rule": "1 if any Output_ch* != 0 (levels 1/2/3 = simplistic/intermediate/sophisticated spoofing)",
        "Units": "rows are receiver epochs; 'windows' here are single rows; channel-presence table does not apply",
    }
    return write_processed(DS, win, flights, splits, card)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        print("written:", build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
