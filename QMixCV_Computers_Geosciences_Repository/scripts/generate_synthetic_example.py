#!/usr/bin/env python3
"""Generate the synthetic example dataset used only for workflow testing."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 180
water = np.clip(rng.normal(13.2, 5.7, n), 1.0, 29.6)
dry = np.clip(rng.normal(1.77, 0.17, n), 1.27, 2.16)
gs = np.clip(rng.normal(2.68, 0.04, n), 2.50, 2.83)
ranges = [(0,41.3,12.0,9.7),(0,48.1,16.5,12.6),(0,66.4,11.2,11.0),(0.8,63.9,17.9,16.2),(0.2,45.9,20.6,11.1),(0,26.4,6.7,6.0)]
parts = [np.clip(rng.normal(mu, sd, n), lo, hi) for lo, hi, mu, sd in ranges]
grav, coarse, medium, fine, silt, clay = parts
cohesion = 4 + 1.2*clay + 9*(dry-1.5) - 0.20*medium - 0.10*coarse - 0.15*water + rng.normal(0,4.0,n)
cohesion = np.clip(cohesion, 0, 82)
friction = 36 - 0.20*clay - 0.045*silt + 3.0*(dry-1.7) - 0.035*water + rng.normal(0,0.9,n)
friction = np.clip(friction,23,38.5)
df = pd.DataFrame({
    "water_content":water, "dry_density":dry, "specific_gravity":gs,
    "gravel_2_5_mm":grav, "coarse_sand_0_5_2_mm":coarse,
    "medium_sand_0_25_0_5_mm":medium, "fine_sand_0_075_0_25_mm":fine,
    "silt_0_005_0_075_mm":silt, "clay_lt_0_005_mm":clay,
    "friction_angle":friction, "cohesion":cohesion,
})
out = Path(__file__).resolve().parents[1] / "data" / "example_synthetic.csv"
df.to_csv(out, index=False, float_format="%.6f")
print(out)
