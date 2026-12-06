# Harmonised telemetry schema (P02.3)

Source of truth: `src/data/schema.py` (the table below is generated from it with `schema_markdown()`).

## Sampling and masks
- Every flight is resampled to a **10 Hz** grid (`t_us` PX4 boot-clock µs, `t_s` seconds from the first grid point).
- Zero-order hold, limited to **0.5 s**: a grid point takes the latest sample no older than 0.5 s; otherwise the value is **NaN** and its mask `m_<channel>` is **0**. Nothing is zero-filled (`grep fillna(0) src/data` is empty, enforced by a test).
- Consequence: a **1 Hz** topic (e.g. GPS on Pixhawk 4) is present on ~50 % of 10 Hz grid points by construction. Every 1 s window still contains ≥ 1 real GPS sample, so window features are unaffected; the per-window `__mfrac` of such channels is ≈ 0.5 in normal operation and drops when the receiver actually stops reporting.
- Only multi-instance 0 of each topic is used.

## Channels (26)
| Channel | Unit | Group | Source (PX4 topic.field; alternatives by version) |
|---|---|---|---|
| `gps_eph` | m | gps | gps.eph |
| `gps_epv` | m | gps | gps.epv |
| `gps_hdop` | - | gps | gps.hdop |
| `gps_sats` | count | gps | gps.satellites_used |
| `gps_noise` | - | gps | gps.noise_per_ms |
| `gps_jamming` | - | gps | gps.jamming_indicator |
| `gps_speed` | m/s | gps | gps.vel_m_s |
| `gps_ekf_hdiv` | m | derived | |GPS fix - EKF global position| (horizontal) |
| `gps_pos_resid` | m | derived | |GPS displacement between fixes - GPS velocity * dt| (GNSS-only) |
| `innov_hpos` | m | ekf | horizontal position innovation of the active aiding source. new: |estimator_innovations.gps_hpos[0:2]|, else |ev_hpos[0:2]| if GPS not fused; old: |ekf2_innovations.vel_pos_innov[3:5]| (GPS or external vision) |
| `innov_hvel` | m/s | ekf | horizontal velocity innovation of the active aiding source. new: |gps_hvel[0:2]| else |ev_hvel[0:2]|; old: |vel_pos_innov[0:2]| |
| `innov_hgt` | m | ekf | new: |baro_vpos|; old: |vel_pos_innov[5]| (active height source) |
| `ekf_pos_ratio` | - | ekf | estimator_status.pos_test_ratio |
| `ekf_vel_ratio` | - | ekf | estimator_status.vel_test_ratio |
| `ekf_hgt_ratio` | - | ekf | estimator_status.hgt_test_ratio |
| `acc_norm` | m/s^2 | imu | |sensor_combined.accelerometer_m_s2| |
| `gyro_norm` | rad/s | imu | |sensor_combined.gyro_rad| |
| `baro_alt` | m | baro | vehicle_air_data.baro_alt_meter | sensor_combined.baro_alt_meter (<=1.9) |
| `mag_norm` | gauss | mag | |vehicle_magnetometer.magnetometer_ga| | |sensor_combined.magnetometer_ga| (<=1.9) |
| `batt_v` | V | power | battery_status.voltage_v |
| `batt_i` | A | power | battery_status.current_a |
| `link_rssi` | - | link | radio_status.rssi | telemetry_status.rssi (<=1.9) |
| `link_rx_rate` | B/s | link | telemetry_status.rate_rx |
| `link_txerr_rate` | B/s | link | telemetry_status.rate_txerr |
| `cpu_load` | - | system | cpuload.load |
| `att_err` | rad | derived | angle(vehicle_attitude.q, vehicle_attitude_setpoint.q_d) |

## PX4 version mapping
| Canonical | PX4 topic names (first present wins) | Versions seen |
|---|---|---|
| GPS | `vehicle_gps_position` → `sensor_gps` | D1 v1.10.1/v1.11.3, RflyMAD v1.12.3, UAV-SEAD (older, 2018–2023) |
| EKF innovations | `estimator_innovations` (≥ 1.11: `gps_hpos`, `gps_hvel`, `baro_vpos`) → `ekf2_innovations` (≤ 1.10: `vel_pos_innov[0..5]` = vel NED, pos NED) | D1 live v1.11.3 (new); D1 sim v1.10.1 and UAV-SEAD (old) |
| Baro / mag | `vehicle_air_data`, `vehicle_magnetometer` (≥ 1.10) → `sensor_combined.baro_alt_meter`, `.magnetometer_ga` (≤ 1.9) | |
| Link | `radio_status.rssi` → `telemetry_status.rssi` (≤ 1.9); `telemetry_status.rate_rx/rate_txerr` | |

Caveat: `innov_hpos`/`innov_hvel` are the innovations of the **active horizontal aiding source**, GPS outdoors or external vision/motion capture indoors (most UAV-SEAD flights are indoor: GPS channels present in 8.4 % of its windows). Do not describe them as GPS innovations when reporting UAV-SEAD. In `ekf2_innovations`, `vel_pos_innov[5]` is the innovation of the **active height source** (usually baro, GPS if `EKF2_HGT_MODE` selects it); in `estimator_innovations` we use `baro_vpos`. `innov_hgt` is therefore comparable only when the height source is baro.

## Non-PX4 sources
- **ALFA (D4, ArduPilot/MAVROS):** built in `src/data/alfa.py` and passed as channel series: GPS accuracy from the fix covariance, `baro_alt` from static pressure, `mag_norm` converted T→G, `att_err` from nav_info commanded vs measured roll/pitch (yaw excluded). EKF, link and CPU channels are absent (mask 0); battery voltage 0.0 means "not measured" and is treated as missing.
- **Mendeley (D3)** and **UAV-NIDD (D10)** are **not** mapped to this schema: receiver-signal and network-frame features respectively, each with its own model head.

## Window features (`src/data/windowing.py`)
1 s windows (10 samples), stride 1 s. Per channel: `last, mean, std, min, max, delta` over present samples, plus `mfrac` (mask fraction): 26 × 7 = **182 features**. A channel with no sample in the window has NaN statistics and `mfrac = 0`. Label = 1 if any sample of the window lies inside an attack/fault interval; −1 = onset unknown (D1 simulated, UAV-SEAD Uncategorized).

## D2 (PX4-SIH) specifics
- EKF-coupled horizontal channels (`innov_hpos`, `innov_hvel`, `ekf_pos_ratio`, `ekf_vel_ratio`, `gps_ekf_hdiv`) are masked in **all** D2 flights: post-hoc GPS spoofing cannot update the EKF, and masking only spoofed flights would leak the label through the mask.
- `gps_pos_resid` (GNSS-only self-consistency) was added for this reason; it flags position steps that the receiver's own velocity does not explain. A velocity-consistent (stealthy) drift is invisible to it by design.
- Four **synthetic** channels exist only in D2 (`syn_seq_delta`, `syn_seal_ok`, `syn_cargo_temp`, `syn_cargo_hum`): message-sequence counter (replay splice) and cargo-seal sensors (seal tamper). D2 windows therefore have 30 × 7 = 210 features. Label them synthetic in every table.
