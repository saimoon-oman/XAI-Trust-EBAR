"""Synthetic non-IID UAV telemetry generator with 4 injected attack types.

Per-timestep telemetry rows are the classification unit (one row = one
onboard-sensor sample), mirroring the feature-per-sample layout used in
public UAV/GPS-spoofing sensor datasets. Each simulated depot is a natural
FL client; depots differ in both benign flight-profile parameters and
attack-type prevalence, which is the source of non-IID heterogeneity
across clients (proposal Section 3 / guideline Section 2.3).

Attack types (exactly 4, per guideline Section 2.3):
  - gps_spoofing
  - replay
  - seal_tamper
  - sensor_dropout
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ATTACK_TYPES = ["gps_spoofing", "replay", "seal_tamper", "sensor_dropout"]

FEATURE_COLUMNS = [
    "gps_lat", "gps_lon", "gps_alt", "gps_hdop", "gps_num_sats", "gps_speed",
    "ins_gps_residual_m",
    "imu_accel_x", "imu_accel_y", "imu_accel_z",
    "imu_gyro_x", "imu_gyro_y", "imu_gyro_z",
    "airspeed", "groundspeed", "heading_deviation_deg", "altitude_rate",
    "rssi_dbm", "packet_loss_rate", "msg_interval_jitter_ms",
    "seq_num_gap", "duplicate_msg_count",
    "seal_status", "seal_tamper_sensor_delta",
    "payload_temp_c", "payload_humidity_pct",
    "battery_voltage", "heartbeat_gap_ms", "sensor_active_frac",
    "distance_from_planned_path_m", "control_input_residual",
]

META_COLUMNS = ["depot_id", "flight_id", "timestep", "label", "attack_type"]


@dataclass
class DepotProfile:
    """Per-depot (per-client) benign distribution + non-IID attack prevalence."""
    depot_id: int
    base_alt_m: float
    base_airspeed: float
    route_length_km: float
    attack_prevalence: np.ndarray  # len == len(ATTACK_TYPES), sums to <=1 (remainder = benign)
    benign_noise_scale: float = field(default=1.0)


class TelemetryGenerator:
    def __init__(self, num_depots: int = 10, flights_per_depot: int = 40,
                 samples_per_flight: int = 200, attack_flight_frac: float = 0.35,
                 seed: int = 0):
        self.num_depots = num_depots
        self.flights_per_depot = flights_per_depot
        self.samples_per_flight = samples_per_flight
        self.attack_flight_frac = attack_flight_frac
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.depot_profiles = [self._make_depot_profile(i) for i in range(num_depots)]

    def _make_depot_profile(self, depot_id: int) -> DepotProfile:
        rng = np.random.default_rng(self.seed * 1000 + depot_id)
        # Dirichlet over [gps_spoofing, replay, seal_tamper, sensor_dropout, "other/none"]
        # gives each depot its own skew in which attack types it mostly sees.
        alpha = rng.uniform(0.3, 1.5, size=len(ATTACK_TYPES) + 1)
        dirich = rng.dirichlet(alpha)
        attack_prevalence = dirich[:len(ATTACK_TYPES)]
        return DepotProfile(
            depot_id=depot_id,
            base_alt_m=rng.uniform(80, 150),
            base_airspeed=rng.uniform(12, 22),
            route_length_km=rng.uniform(3, 15),
            attack_prevalence=attack_prevalence,
            benign_noise_scale=rng.uniform(0.7, 1.3),
        )

    def _benign_series(self, profile: DepotProfile, n: int, rng: np.random.Generator) -> dict:
        t = np.arange(n)
        alt = profile.base_alt_m + rng.normal(0, 1.5 * profile.benign_noise_scale, n).cumsum() * 0.02
        airspeed = profile.base_airspeed + rng.normal(0, 0.5 * profile.benign_noise_scale, n)
        groundspeed = airspeed + rng.normal(0, 0.3, n)
        lat0, lon0 = rng.uniform(23.6, 23.9), rng.uniform(90.3, 90.5)
        progress = np.linspace(0, 1, n)
        lat = lat0 + progress * (profile.route_length_km / 111.0) + rng.normal(0, 1e-5, n)
        lon = lon0 + progress * (profile.route_length_km / 111.0) + rng.normal(0, 1e-5, n)

        data = {
            "gps_lat": lat,
            "gps_lon": lon,
            "gps_alt": alt,
            "gps_hdop": np.clip(rng.normal(0.9, 0.15, n), 0.4, 3.0),
            "gps_num_sats": np.clip(rng.normal(10, 1.5, n).round(), 5, 14),
            "gps_speed": groundspeed,
            "ins_gps_residual_m": np.abs(rng.normal(0.5, 0.3, n)),
            "imu_accel_x": rng.normal(0, 0.3, n),
            "imu_accel_y": rng.normal(0, 0.3, n),
            "imu_accel_z": rng.normal(9.81, 0.15, n),
            "imu_gyro_x": rng.normal(0, 0.05, n),
            "imu_gyro_y": rng.normal(0, 0.05, n),
            "imu_gyro_z": rng.normal(0, 0.05, n),
            "airspeed": airspeed,
            "groundspeed": groundspeed,
            "heading_deviation_deg": rng.normal(0, 2.0, n),
            "altitude_rate": np.gradient(alt),
            "rssi_dbm": rng.normal(-65, 4, n),
            "packet_loss_rate": np.clip(rng.normal(0.01, 0.01, n), 0, 1),
            "msg_interval_jitter_ms": np.abs(rng.normal(5, 3, n)),
            "seq_num_gap": np.zeros(n),
            "duplicate_msg_count": np.zeros(n),
            "seal_status": np.zeros(n),
            "seal_tamper_sensor_delta": np.abs(rng.normal(0.05, 0.03, n)),
            "payload_temp_c": rng.normal(4.0, 0.5, n),  # cold-chain medical payload
            "payload_humidity_pct": rng.normal(45, 5, n),
            "battery_voltage": np.clip(22.2 - progress * 1.5 + rng.normal(0, 0.05, n), 18.0, 22.5),
            "heartbeat_gap_ms": np.abs(rng.normal(100, 10, n)),
            "sensor_active_frac": np.clip(rng.normal(1.0, 0.01, n), 0.9, 1.0),
            "distance_from_planned_path_m": np.abs(rng.normal(1.0, 0.5, n)),
            "control_input_residual": np.abs(rng.normal(0.1, 0.05, n)),
        }
        return data

    def _inject_attack(self, data: dict, attack_type: str, onset_frac: float,
                        n: int, rng: np.random.Generator) -> np.ndarray:
        """Mutates `data` in place from the onset index onward; returns binary label array."""
        onset = int(onset_frac * n)
        label = np.zeros(n, dtype=int)
        label[onset:] = 1
        idx = np.arange(onset, n)
        ramp = np.linspace(0, 1, len(idx))

        if attack_type == "gps_spoofing":
            drift = ramp * rng.uniform(30, 150)  # meters-scale forged position drift
            data["gps_lat"][idx] += drift / 111000.0
            data["gps_lon"][idx] += drift / 111000.0
            data["ins_gps_residual_m"][idx] += drift * rng.uniform(0.8, 1.2)
            # spoofers typically keep reported HDOP/sat-count plausible
            data["gps_hdop"][idx] = np.clip(data["gps_hdop"][idx] + rng.normal(0, 0.05, len(idx)), 0.4, 3.0)
            data["control_input_residual"][idx] += ramp * rng.uniform(0.2, 0.6)

        elif attack_type == "replay":
            data["seq_num_gap"][idx] = rng.integers(-5, -1, len(idx))
            data["duplicate_msg_count"][idx] = rng.integers(1, 6, len(idx))
            data["msg_interval_jitter_ms"][idx] = np.abs(rng.normal(0.5, 0.2, len(idx)))  # unnaturally regular
            data["rssi_dbm"][idx] = data["rssi_dbm"][onset] + rng.normal(0, 0.3, len(idx))  # frozen-ish signal

        elif attack_type == "seal_tamper":
            data["seal_status"][idx] = 1
            data["seal_tamper_sensor_delta"][idx] += ramp * rng.uniform(1.5, 4.0)
            data["payload_temp_c"][idx] += ramp * rng.uniform(3, 8)  # cold-chain break
            data["payload_humidity_pct"][idx] += ramp * rng.uniform(10, 25)

        elif attack_type == "sensor_dropout":
            data["heartbeat_gap_ms"][idx] += ramp * rng.uniform(300, 1500)
            data["sensor_active_frac"][idx] = np.clip(1.0 - ramp * rng.uniform(0.3, 0.8), 0.1, 1.0)
            # stale/held-value freeze on GPS+IMU during dropout windows
            freeze_mask = rng.random(len(idx)) < 0.6
            for col in ("gps_lat", "gps_lon", "gps_alt", "imu_accel_x", "imu_accel_y", "imu_accel_z"):
                held = data[col][idx]
                held = np.where(freeze_mask, data[col][onset], held)
                data[col][idx] = held
        else:
            raise ValueError(f"unknown attack_type: {attack_type}")

        return label

    def generate_flight(self, profile: DepotProfile, flight_id: int, rng: np.random.Generator) -> pd.DataFrame:
        n = self.samples_per_flight
        data = self._benign_series(profile, n, rng)
        is_attack_flight = rng.random() < self.attack_flight_frac
        attack_type = "none"
        label = np.zeros(n, dtype=int)

        if is_attack_flight:
            weights = profile.attack_prevalence / profile.attack_prevalence.sum()
            attack_type = rng.choice(ATTACK_TYPES, p=weights)
            onset_frac = rng.uniform(0.2, 0.7)  # randomized per-flight onset timing
            label = self._inject_attack(data, attack_type, onset_frac, n, rng)

        df = pd.DataFrame(data)
        df["depot_id"] = profile.depot_id
        df["flight_id"] = flight_id
        df["timestep"] = np.arange(n)
        df["label"] = label
        df["attack_type"] = attack_type
        return df[META_COLUMNS + FEATURE_COLUMNS]

    def generate(self) -> pd.DataFrame:
        frames = []
        flight_counter = 0
        for profile in self.depot_profiles:
            depot_rng = np.random.default_rng(self.seed * 7919 + profile.depot_id)
            for _ in range(self.flights_per_depot):
                frames.append(self.generate_flight(profile, flight_counter, depot_rng))
                flight_counter += 1
        return pd.concat(frames, ignore_index=True)

    def metadata(self) -> dict:
        return {
            "seed": self.seed,
            "num_depots": self.num_depots,
            "flights_per_depot": self.flights_per_depot,
            "samples_per_flight": self.samples_per_flight,
            "attack_flight_frac": self.attack_flight_frac,
            "attack_types": ATTACK_TYPES,
            "depot_attack_prevalence": {
                p.depot_id: dict(zip(ATTACK_TYPES, p.attack_prevalence.tolist()))
                for p in self.depot_profiles
            },
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-depots", type=int, default=15)
    ap.add_argument("--flights-per-depot", type=int, default=40)
    ap.add_argument("--samples-per-flight", type=int, default=200)
    ap.add_argument("--attack-flight-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="data/synthetic/telemetry.csv")
    args = ap.parse_args()

    gen = TelemetryGenerator(
        num_depots=args.num_depots,
        flights_per_depot=args.flights_per_depot,
        samples_per_flight=args.samples_per_flight,
        attack_flight_frac=args.attack_flight_frac,
        seed=args.seed,
    )
    df = gen.generate()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(gen.metadata(), indent=2))

    print(f"Wrote {len(df)} rows ({df['flight_id'].nunique()} flights, "
          f"{df['depot_id'].nunique()} depots) to {out_path}")
    print(f"Label balance: {df['label'].value_counts(normalize=True).to_dict()}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
