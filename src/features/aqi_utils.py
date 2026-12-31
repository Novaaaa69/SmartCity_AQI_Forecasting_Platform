"""CPCB National AQI calculation and GRAP stage mapping."""
from __future__ import annotations

from typing import Tuple

# PM2.5 24-hr breakpoints → (C_low, C_high, I_low, I_high)
PM25_BREAKPOINTS = [
    (0, 30, 0, 50),
    (31, 60, 51, 100),
    (61, 90, 101, 200),
    (91, 120, 201, 300),
    (121, 250, 301, 400),
    (251, 380, 401, 500),
]

CATEGORIES = [
    "Good",
    "Satisfactory",
    "Moderately Polluted",
    "Poor",
    "Very Poor",
    "Severe",
]


def pm25_to_aqi(pm25: float) -> Tuple[int, str]:
    """Convert 24-hr mean PM2.5 (µg/m³) to CPCB AQI and category."""
    if pm25 is None or (isinstance(pm25, float) and (pm25 != pm25)):  # NaN
        return 0, "Unknown"
    if pm25 < 0:
        pm25 = 0.0
    # Cap extremely high values for index stability
    if pm25 > 500:
        return 500, "Severe"

    for i, (c_lo, c_hi, i_lo, i_hi) in enumerate(PM25_BREAKPOINTS):
        if c_lo <= pm25 <= c_hi or (i == len(PM25_BREAKPOINTS) - 1 and pm25 >= c_lo):
            # Linear interpolation
            if c_hi == c_lo:
                aqi = i_hi
            else:
                aqi = ((i_hi - i_lo) / (c_hi - c_lo)) * (pm25 - c_lo) + i_lo
            aqi = int(round(aqi))
            aqi = max(0, min(500, aqi))
            cat = CATEGORIES[min(i, len(CATEGORIES) - 1)]
            if aqi >= 401:
                cat = "Severe"
            elif aqi >= 301:
                cat = "Very Poor"
            elif aqi >= 201:
                cat = "Poor"
            elif aqi >= 101:
                cat = "Moderately Polluted"
            elif aqi >= 51:
                cat = "Satisfactory"
            else:
                cat = "Good"
            return aqi, cat
    return 500, "Severe"


def aqi_to_grap_stage(aqi: int) -> int:
    """Map AQI to GRAP stage (0–4)."""
    if aqi is None or aqi != aqi:
        return 0
    if aqi >= 451:
        return 4
    if aqi >= 401:
        return 3
    if aqi >= 301:
        return 2
    if aqi >= 201:
        return 1
    return 0


def grap_stage_name(stage: int) -> str:
    names = {
        0: "No GRAP / Good–Moderate",
        1: "Stage I – Poor",
        2: "Stage II – Very Poor",
        3: "Stage III – Severe",
        4: "Stage IV – Severe+",
    }
    return names.get(stage, "Unknown")


def grap_actions(stage: int) -> list[str]:
    """Return key recommended actions for a GRAP stage (CAQM-aligned summary)."""
    actions = {
        0: ["Routine monitoring", "Continue baseline dust-control & vehicle enforcement"],
        1: [
            "Enforce dust mitigation at C&D sites",
            "Mechanised road sweeping & water sprinkling on key corridors",
            "Strict vehicle emission norm enforcement",
            "Ban open burning of waste / biomass",
        ],
        2: [
            "Intensify daily mechanised / vacuum sweeping + dust suppressants",
            "Regulated DG set operations (dual-fuel / ECD preferred)",
            "Augment public transport (CNG/electric buses, metro frequency)",
            "Discourage private vehicles (higher parking fees where applicable)",
            "Stop coal / firewood in hotels & open eateries where feasible",
        ],
        3: [
            "Ban specified dust-generating C&D activities (excavation, demolition, etc.)",
            "Restrict BS-III petrol & BS-IV diesel LMVs in Delhi + key NCR districts",
            "Restrict older diesel MGVs / LCVs (except essential commodities)",
            "Close stone crushers, brick kilns, hot-mix plants in NCR",
            "Intensify public transport; encourage WFH where feasible",
        ],
        4: [
            "Stop entry of truck traffic into Delhi (except essential commodities)",
            "Ban construction & demolition activities (limited exemptions)",
            "Hybrid / online classes for schools (Class VI–IX, XI)",
            "50% office strength / WFH as decided by authorities",
            "Emergency measures as directed by CAQM",
        ],
    }
    return actions.get(stage, [])