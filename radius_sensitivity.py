"""
radius_sensitivity.py — Choose the satellite collocation radius empirically.
"""
import logging
import pandas as pd
import numpy as np
from scipy import stats

LOGGER = logging.getLogger(__name__)


def radius_comparison(master_by_radius: dict[int, pd.DataFrame],
                      satellite_col: str = "no2_col",
                      label_col: str = "no2") -> pd.DataFrame:
    """
    Compare collocation radii on three criteria at once.

    A larger radius trades representativeness against noise:
      - n_valid rises, because more pixels survive cloud screening
      - mean_pixels rises, reducing retrieval noise as ~1/sqrt(n)
      - correlation with the ground label rises, then falls once the radius
        pulls in air that never reached the station

    Pick the radius at the correlation maximum, not the largest one.
    """
    rows = []
    for radius, df in sorted(master_by_radius.items()):
        sub = df[[satellite_col, label_col, f"{satellite_col}_count"]].dropna()
        if len(sub) < 30:
            LOGGER.warning("Radius %d km: only %d paired rows; skipping.", radius, len(sub))
            continue
        r_p, p_p = stats.pearsonr(sub[satellite_col], sub[label_col])
        r_s, _ = stats.spearmanr(sub[satellite_col], sub[label_col])
        rows.append({
            "radius_km": radius,
            "n_valid": len(sub),
            "mean_pixels": sub[f"{satellite_col}_count"].mean().round(1),
            "pearson_r": round(r_p, 3),
            "spearman_r": round(r_s, 3),
            "p_value": f"{p_p:.2e}",
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        best = out.loc[out["pearson_r"].idxmax(), "radius_km"]
        LOGGER.info("Highest correlation at radius = %s km", best)
    return out