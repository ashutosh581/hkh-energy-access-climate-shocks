"""A SYNTHETIC dataset with the same structure as the survey.

The ICIMOD household survey cannot be redistributed. This generator creates
fake households with the same variables, the same index constructions and
the same nesting (households in 21 districts in four basins). It exists so
the full pipeline can be run and checked.

The outcome is generated with *known* coefficients (by default the paper's
preferred Model 5 point estimates), so you can see whether the estimator
recovers them. Nothing produced from this data is a finding about the
Hindu Kush Himalaya.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indices import climate_shock_index, eti_raw, eti_tier, mepi

# district counts per basin chosen to total 21, with the Upper Indus in 3 districts as in the paper
BASINS = {
    "Koshi": dict(country="Nepal", districts=6, share=2310 / 8083, energy=0.0, exposure=1.25),
    "Eastern Brahmaputra": dict(country="India", districts=7, share=2647 / 8083, energy=-0.4, exposure=1.15),
    "Upper Indus": dict(country="Pakistan", districts=3, share=1139 / 8083, energy=-0.2, exposure=0.6),
    "Salween-Mekong": dict(country="China", districts=5, share=1987 / 8083, energy=1.6, exposure=0.7),
}
PAPER_MODEL5 = dict(beta1=0.083, beta2=0.0036, beta3=-0.00097)
CONTROLS = ["asset_index", "household_size", "head_education", "female_head", "landholding_ha",
            "coping_capacity_index", "zone_lowland_terai", "zone_hills", "zone_high_hills", "zone_mountains",
            "country_nepal", "country_pakistan", "country_india"]


def make_households(n: int = 8083, seed: int = 7, beta1: float = PAPER_MODEL5["beta1"],
                    beta2: float = PAPER_MODEL5["beta2"], beta3: float = PAPER_MODEL5["beta3"],
                    noise_sd: float = 0.45) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for basin, b in BASINS.items():
        nb = int(round(n * b["share"]))
        for k in range(b["districts"]):
            nd = nb // b["districts"] + (1 if k < nb % b["districts"] else 0)
            zone = rng.choice(["lowland_terai", "hills", "high_hills", "mountains"], p=[0.12, 0.2, 0.29, 0.39])
            rows.append(dict(basin=basin, country=b["country"], district=f"{basin[:3].upper()}-{k + 1}",
                             zone=zone, n=nd, energy=b["energy"] + rng.normal(0, 0.3),
                             exposure=b["exposure"] * rng.uniform(0.75, 1.3), fe=rng.normal(0, 0.25)))
    hh = []
    for d in rows:
        m = d["n"]
        asset = rng.normal(0, 0.72, m)
        size = 1 + rng.poisson(4.6, m)
        educ = np.clip(1 + rng.poisson(0.45 + 0.3 * (asset > 0.5), m), 1, 6)
        female = rng.random(m) < 0.118
        land = rng.lognormal(-1.2, 1.0, m)
        latent = d["energy"] + 0.9 * asset + rng.normal(0, 0.8, m)
        # cooking: mostly solid biomass (score 1); clean fuels (4) only for the best-off
        c_lat = latent + rng.normal(0, 0.4, m)
        cook = np.where(c_lat > 1.55, 4.0, np.where(c_lat > 1.25, 2.0, np.where(c_lat < -1.6, 0.0, 1.0)))
        light = np.clip(np.round(2.3 + 0.8 * latent + rng.normal(0, 0.9, m)), 0, 4)
        elec = np.clip(np.round(2.0 + 0.8 * latent + rng.normal(0, 1.0, m)), 0, 4)
        raw = eti_raw(cook, light, elec)
        tier = eti_tier(raw)
        # higher-tier households face somewhat lower exposure (paper: corr(ETI, CSI) = -0.23)
        lam = np.clip(d["exposure"] * (3.4 - 0.3 * (tier - 3)), 0.05, None)
        n_ev = np.clip(rng.poisson(lam), 0, 8)
        sev = np.clip(np.round(rng.normal(3.1, 1.0, m)), 1, 5)
        csi = climate_shock_index(n_ev, np.where(n_ev > 0, sev, 0))
        cci = np.where(n_ev > 0, rng.poisson(1.0 + 0.03 * csi), 0)
        y = (3.9 + d["fe"] + 0.30 * asset + 0.06 * np.log(size) + 0.03 * educ + 0.08 * np.log1p(land)
             + beta1 * tier + beta2 * csi + beta3 * tier * csi + rng.normal(0, noise_sd, m))
        hh.append(pd.DataFrame(dict(
            basin=d["basin"], country=d["country"], district=d["district"], zone=d["zone"],
            asset_index=asset, household_size=size, head_education=educ, female_head=female.astype(int),
            landholding_ha=land, coping_capacity_index=cci, cooking_score=cook, lighting_score=light,
            electricity_score=elec, eti_raw=raw, eti=tier, mepi=mepi(cook, light, elec),
            n_climate_events=n_ev, peak_severity=np.where(n_ev > 0, sev, 0), csi=csi, log_food=y)))
    df = pd.concat(hh, ignore_index=True)
    for z in ["lowland_terai", "hills", "high_hills", "mountains"]:
        df[f"zone_{z}"] = (df["zone"] == z).astype(int)
    for c in ["Nepal", "Pakistan", "India"]:
        df[f"country_{c.lower()}"] = (df["country"] == c).astype(int)
    df.attrs["synthetic"] = True
    df.attrs["planted"] = dict(beta1=beta1, beta2=beta2, beta3=beta3)
    return df
