# Energy access as adaptive infrastructure in the Hindu Kush Himalaya

[![Paper](https://img.shields.io/badge/Energy%20Policy-in%20press%2C%20115753-1D5C84)](https://doi.org/10.1016/j.enpol.2026.115753)
[![Tests](https://github.com/ashutosh581/hkh-energy-access-climate-shocks/actions/workflows/tests.yml/badge.svg)](https://github.com/ashutosh581/hkh-energy-access-climate-shocks/actions/workflows/tests.yml)
[![Interactive map](https://img.shields.io/badge/interactive-basin%20map-C0435E)](https://ashutoshdev.com.np/#art-hkh)

Companion code for **Dev, Brent, Anderson & Thapa (2026)**, *Evaluating energy access as adaptive infrastructure: A double machine learning assessment of energy access, climate shocks, household welfare, and the asymmetric loss pattern in the Hindu Kush Himalaya*, Energy Policy (in press), 115753. [doi.org/10.1016/j.enpol.2026.115753](https://doi.org/10.1016/j.enpol.2026.115753)

> **Does modern energy protect mountain households when climate shocks hit, or does it mainly raise their everyday living standard?**

The study uses survey data on **8,083 households in 21 districts** across four river basins in Nepal, India, Pakistan and China. It compares households within the same district and adjusts flexibly for wealth and household characteristics, using Double Machine Learning.

![The four study basins](figures/study_basins.svg)

## Findings

1. **Energy access goes with better welfare.** Within districts, households in the top energy tier record about **17 % higher food consumption value** than those in the bottom tier, or about 5 % per tier.
2. **The advantage narrows as shocks become more frequent.** The top-versus-bottom difference is **24 % at the average shock level and 19.5 % at a shock index of 40**. It is statistically undetectable among the **21 % of households facing the most severe shocks**.
3. **The narrowing comes from the top tier**, the only tier where households have switched to clean cooking fuel. It is driven by how *often* shocks occur rather than by self-rated severity.

This pattern supports the **Asymmetric Loss Hypothesis** (energy access raises baseline welfare, so better-off households have more to lose) over the **Buffer Hypothesis** (energy access protects households during shocks).

**For policy:** count energy access as a development benefit, not as climate-shock insurance. Clean cooking should be paired with secure fuel supply and shock-responsive support.

![Top versus bottom energy tier across shock intensity](figures/tier_gap_vs_shocks.png)

## Data

The ICIMOD **Poverty and Vulnerability Assessment** household survey (2011–2013), called VACA in the paper.

| Basin | Country | Households | Mean energy tier (1–5) | Mean shock index | Cooking-deprived |
|---|---|---:|---:|---:|---:|
| Koshi | Nepal | 2,310 | 2.70 | 39.1 | 93.0 % |
| Eastern Brahmaputra | India | 2,647 | 2.27 | 35.4 | 81.4 % |
| Upper Indus | Pakistan | 1,139 | 2.39 | 18.4 | 98.2 % |
| Salween–Mekong | China | 1,987 | 4.46 | 21.3 | 51.5 % |
| **Pooled** | | **8,083** | **2.95** | **30.6** | **79.7 %** |

**The survey microdata belong to ICIMOD and are not in this repository.** As the paper states, data will be made available on request. Contact the corresponding author, or ICIMOD for access to the survey. Everything here runs on a **synthetic dataset** with the same structure (see below).

## Measures

| Measure | Construction |
|---|---|
| **Energy Tier Index (ETI)** | Each household is scored 0–4 on cooking fuel (Multi-Tier Framework), lighting source and daily electricity hours. ETI<sub>raw</sub> is the mean of these scores. Tiers 1–5 are quintile groups with upper-inclusive cut-points 1.333, 2.000, 2.333 and 2.667. Tier 5 is where the switch to clean cooking happens. |
| **Climate Shock Index (CSI)** | CSI = *n* × *s* / 40 × 100. *n* is the number of climate-linked events over five years (42 IPCC-classified hazard codes, 0–8 events). *s* is the peak self-rated severity (1–5). |
| **MEPI** | Alkire–Foster energy poverty: a household is deprived in cooking, lighting or electricity when that score is ≤ 1, and energy-poor when deprived on at least 2 of the 3 dimensions. |
| **Outcome *Y*** | ln(1 + monthly food consumption value, 14 food groups, USD) |

Code: [`hkh_dml/indices.py`](hkh_dml/indices.py)

## Method

The preferred model (Model 5) is

**Y = β₁·ETI + β₂·CSI + β₃·(ETI × CSI) + g(X) + μ<sub>district</sub> + ε**

- **H1, Buffer Hypothesis:** β₃ ≥ 0, the energy advantage is maintained or grows under severe shocks.
- **H2, Asymmetric Loss Hypothesis:** β₃ < 0, the energy advantage narrows under severe shocks.

| Step | What the paper does | Code |
|---|---|---|
| Estimator | Partially linear DML (Chernozhukov et al., 2018). Each treatment term is estimated with the other two as controls, using the same folds. | [`dml.py`](hkh_dml/dml.py) |
| Controls *X* | 13 variables: asset index, household size, head's education, female head, landholding, Coping Capacity Index, 4 physiographic zones, 3 countries ([list](data/appendixA_controls.csv)) | |
| Fixed effects | District means removed from outcome, treatments and controls before cross-fitting; the country indicators are then absorbed | `demean_within` |
| Nuisance learner | LASSO, penalty chosen by 5-fold CV inside each training sample. Gradient-boosted trees are a sensitivity check (200 trees, depth 4, learning rate 0.05, subsample 0.8). | `default_learner` |
| Cross-fitting | **Cluster-indexed**: the 21 districts, not individual households, are split into 5 folds, so no district appears in both training and test data | `cluster_folds` |
| Aggregation | DML2 pooled score; median over repeated random partitions (100 for the main table) | `fit_plr` |
| Inference | **Restricted wild-cluster bootstrap-t** (null imposed, B = 999), because 21 clusters are too few for asymptotic errors. Rademacher weights for the pooled models, Webb six-point weights for the 5–7-cluster basin models. | [`wild_bootstrap.py`](hkh_dml/wild_bootstrap.py) |

### Main estimates (Table 6, N = 8,061)

| | (2) DML | (3) DML, interaction | (4) DML, district FE | **(5) DML, interaction, district FE** |
|---|---:|---:|---:|---:|
| β₁ ETI | +0.021 | +0.087* | +0.047*** | **+0.083\*\*\*** |
| β₂ CSI | – | +0.0051* | – | **+0.0036\*\*** |
| β₃ ETI × CSI | – | −0.00175** | – | **−0.00097\*\*** |
| ETI effect at mean CSI (30.6) | – | +0.034 | – | **+0.054** |

Stars come from wild-cluster bootstrap p-values (B = 999): \*\*\* p < 0.01, \*\* p < 0.05, \* p < 0.10. The full table is in [`data/table6_main_estimates.csv`](data/table6_main_estimates.csv).

**Robustness (from the paper):**
- **Controls:** β₃ barely moves when the Coping Capacity Index is dropped (−0.00099) or when only pre-determined controls are used (−0.00089, p = 0.007).
- **Tier indicators:** entering tiers as indicators concentrates the narrowing in Tier 5 (Tier 5 × CSI = −0.00309, p = 0.034).
- **Omitted confounding:** robustness value 5.2 %, against 3.0 % for the asset index; Oster's δ = 1.66.
- **Energy measured at ward level:** using the leave-one-out ward mean ETI gives β₃ = −0.00184 (p = 0.022).
- **Type of hazard:** the interaction is larger for infrastructure-damaging hazards (−0.00256, p = 0.005).
- **Basins differ:** equal coefficients across basins are rejected (χ²(9) = 37.5).

## Run it

```bash
git clone https://github.com/ashutosh581/hkh-energy-access-climate-shocks
cd hkh-energy-access-climate-shocks
pip install -r requirements.txt
python examples/01_run_synthetic.py          # ~30 s; add --full for 100 partitions and B = 999
```

```
SYNTHETIC DATA - not the ICIMOD survey

Model 5 (preferred): DML interaction, district fixed effects, 10 controls
term               coef        SE    WCB p
ETI            +0.07699   0.00558    0.000
CSI            +0.00303   0.00045    0.000
ETIxCSI        -0.00068   0.00016    0.000
N = 8083, clusters = 21, district FE (within)

planted : ETI +0.08300  CSI +0.00360  ETIxCSI -0.00097
```

The synthetic households are generated with the paper's Model 5 coefficients **planted**, so you can see whether the estimator recovers them. A single draw is off by sampling noise; this one is 1–2 standard errors from the planted values. Averaged over 30 draws, the estimates are +0.0819, +0.00345 and −0.00092. **Synthetic results say nothing about the Himalaya.**

**With the real survey:** build a data frame with the columns used in [`examples/01_run_synthetic.py`](examples/01_run_synthetic.py), use [`hkh_dml/indices.py`](hkh_dml/indices.py) for ETI, CSI and MEPI, and call `fit_plr(...)` with `n_partitions=100, bootstrap_reps=999`.

```python
from hkh_dml import fit_plr
res = fit_plr(y, {"ETI": eti, "CSI": csi, "ETIxCSI": eti * csi}, X, district,
              fixed_effects=True, n_partitions=100, bootstrap_reps=999)
print(res.summary())
```

`pytest` checks:
- the index formulas and tier cut-points;
- that folds never split a district;
- that the estimator recovers planted coefficients;
- that the bootstrap holds its size under the null.

## Repository

```
hkh_dml/      indices.py · dml.py (cluster-cross-fitted PLR-DML) · wild_bootstrap.py · synthetic.py
data/         published tables: basin summary (Table 3), main estimates (Table 6), controls (Appendix A)
examples/     01_run_synthetic.py · 02_figures.py (figures from the published estimates)
figures/      study-basin map and result figures
tests/        pytest suite
```

## Cite

```bibtex
@article{dev2026hkh,
  title   = {Evaluating energy access as adaptive infrastructure: A double machine learning assessment of energy access, climate shocks, household welfare, and the asymmetric loss pattern in the {Hindu Kush Himalaya}},
  author  = {Dev, Ashutosh and Brent, Alan and Anderson, Timothy and Thapa, Gokarna Bahadur},
  journal = {Energy Policy},
  pages   = {115753},
  year    = {2026},
  note    = {In press},
  doi     = {10.1016/j.enpol.2026.115753}
}
```

**Licence:** code MIT ([LICENSE](LICENSE)). The base map uses Natural Earth (public domain). The survey data are ICIMOD's and are not included.

Te Herenga Waka — Victoria University of Wellington · Kathmandu University · Stellenbosch University · Charles Sturt University.
Author: [Ashutosh Dev](https://ashutoshdev.com.np)
