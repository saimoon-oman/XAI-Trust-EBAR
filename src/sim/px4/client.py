"""Minimal MAVSDK v4 (native binding, asyncio wrapper) client for PX4 SIH flights.

MAVSDK >= 4 replaced the gRPC-based API: plugins are ``<Name>Async(system)`` objects from
``mavsdk.asyncio.plugins``, and one-shot telemetry reads are coroutines (e.g. ``await tel.home()``).
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
from mavsdk.asyncio.plugins.action import ActionAsync
from mavsdk.asyncio.plugins.failure import FailureAsync
from mavsdk.asyncio.plugins.mission import MissionAsync
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync
from mavsdk.plugins.failure import FailureType, FailureUnit
from mavsdk.plugins.mission import MissionItem, MissionPlan


@dataclass
class Vehicle:
    mavsdk: Mavsdk
    system: object
    action: ActionAsync
    mission: MissionAsync
    telemetry: TelemetryAsync
    failure: FailureAsync


async def connect(url: str = "udpin://0.0.0.0:14540", timeout_s: float = 60.0) -> Vehicle:
    m = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    await m.add_any_connection(url)
    system = await m.first_autopilot(timeout_s=timeout_s)
    if system is None:
        m.destroy()
        raise TimeoutError(f"no autopilot on {url} within {timeout_s} s")
    return Vehicle(m, system, ActionAsync(system), MissionAsync(system), TelemetryAsync(system), FailureAsync(system))


async def wait_ready(v: Vehicle, expect_home: tuple[float, float] | None = None, timeout_s: float = 180.0,
                     poll_s: float = 0.5, tol_deg: float = 0.01) -> tuple[float, float]:
    """Wait for a real fix: health_all_ok and a home position that is non-zero and near ``expect_home``.

    Telemetry reads can return default-initialised values before the first MAVLink message arrives, so
    health flags alone are not trusted (a (0, 0) home made PX4 deny the first pilot mission).
    """
    async def _loop():
        while True:
            try:
                ok = await v.telemetry.health_all_ok()
                home = await v.telemetry.home()
            except Exception:
                ok, home = False, None
            if ok and home is not None and math.isfinite(home.latitude_deg) and abs(home.latitude_deg) + abs(home.longitude_deg) > 1e-3:
                if expect_home is None or (abs(home.latitude_deg - expect_home[0]) < tol_deg and abs(home.longitude_deg - expect_home[1]) < tol_deg):
                    return home.latitude_deg, home.longitude_deg
            await asyncio.sleep(poll_s)
    return await asyncio.wait_for(_loop(), timeout_s)


def offset(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    return (lat + north_m / 111_320.0, lon + east_m / (111_320.0 * math.cos(math.radians(lat))))


def mission_item(lat: float, lon: float, alt_m: float, speed_m_s: float, loiter_s: float = float("nan")) -> MissionItem:
    return MissionItem(latitude_deg=lat, longitude_deg=lon, relative_altitude_m=alt_m, speed_m_s=speed_m_s,
                       is_fly_through=math.isnan(loiter_s), loiter_time_s=loiter_s, acceptance_radius_m=2.0)


async def fly_mission(v: Vehicle, items: list[MissionItem], timeout_s: float, on_tick=None, poll_s: float = 0.5) -> dict:
    """Upload, arm, start; return to launch and land; poll until disarmed. ``on_tick(t_s)`` may inject failures."""
    await v.mission.set_return_to_launch_after_mission(True)
    await v.mission.upload_mission(MissionPlan(items))
    for attempt in range(10):  # arming/mission start can be denied for a few seconds after the fix
        try:
            await v.action.arm()
            await v.mission.start_mission()
            break
        except Exception:
            if attempt == 9:
                raise
            await asyncio.sleep(2.0)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    seen_air = False

    async def _loop():
        nonlocal seen_air
        while True:
            t = loop.time() - t0
            if on_tick is not None:
                await on_tick(t)
            seen_air |= await v.telemetry.in_air()
            if seen_air and not await v.telemetry.armed():
                return t
            await asyncio.sleep(poll_s)
    wall = await asyncio.wait_for(_loop(), timeout_s)
    return {"wall_s": wall, "airborne": seen_air}


async def inject(v: Vehicle, unit: str, ftype: str, instance: int = 0) -> None:
    await v.failure.inject(FailureUnit[f"SENSOR_{unit.upper()}"], FailureType[ftype.upper()], instance)
