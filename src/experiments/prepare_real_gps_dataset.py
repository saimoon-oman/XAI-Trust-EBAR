"""Real-world dataset experiment (user request): converts and prepares the
Mendeley "A DATASET for GPS Spoofing Detection on Unmanned Aerial System"
dataset (Aissou et al., DOI 10.17632/z7dj3yyzt8.3) for the same binary
trust/attack classification task as the synthetic telemetry generator.

Raw file: data/raw/gps_spoofing_mendeley/GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx
158,177 rows x 112 columns: 13 GPS-receiver feature groups (PRN,
Carrier_Doppler_hz, Pseudorange_m, RX_time, TOW_at_current_symbol_s,
Carrier_phase_cycles, EC, LC, PC, PIP, PQP, TCD, CN0) x 8 parallel
channels (ch0-ch7), plus an 8-channel "Output" label group.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

RAW_PATH = Path("data/raw/gps_spoofing_mendeley/GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx")
OUT_CSV = Path("data/raw/gps_spoofing_mendeley/gps_spoofing_processed.csv")

FEATURE_GROUPS = ["PRN", "Carrier_Doppler_hz", "Pseudorange_m", "RX_time",
                  "TOW_at_current_symbol_s", "Carrier_phase_cycles", "EC", "LC",
                  "PC", "PIP", "PQP", "TCD", "CN0"]
N_CHANNELS = 8


def main():
    print(f"Loading {RAW_PATH} (single sequential pass)...")
    wb = openpyxl.load_workbook(RAW_PATH, read_only=True)
    ws = wb["Sheet1"]

    col_names = []
    for group in FEATURE_GROUPS:
        for ch in range(N_CHANNELS):
            col_names.append(f"{group}_ch{ch}")
    label_names = [f"Output_ch{ch}" for ch in range(N_CHANNELS)]
    all_names = col_names + label_names

    rows_out = []
    row_iter = ws.iter_rows(min_row=3, values_only=True)  # skip 2 header rows
    n_read = 0
    label_value_counts = {}
    for row in row_iter:
        if row is None or all(v is None for v in row):
            continue
        rows_out.append(row)
        n_read += 1
        # track distinct label values across all 8 output channels for this row
        for v in row[104:112]:
            label_value_counts[v] = label_value_counts.get(v, 0) + 1
        if n_read % 40000 == 0:
            print(f"  ...{n_read} rows read")

    wb.close()
    print(f"Total rows read: {n_read}")
    print("Output-column value distribution:", label_value_counts)

    df = pd.DataFrame(rows_out, columns=all_names)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(df)} rows, {len(df.columns)} columns)")


if __name__ == "__main__":
    main()
