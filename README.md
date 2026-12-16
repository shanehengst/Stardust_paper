# Stardust paper — analysis scripts, inputs and figures

Supporting material for

> Hengst, S. et al., *Stardust: small dust grain dynamics in debris discs*, MNRAS (accepted, 2026).

The Stardust model itself (importable package and a minimal driver) lives in the companion repository
<https://github.com/shanehengst/Stardust>. This repository holds the paper-specific scripts, input files
and the figure outputs that appear in the manuscript.

## What the paper does

Stardust is a 1-D forward model of a debris disc. Grains are injected from a parent planetesimal belt and
followed under stellar gravity, radiation pressure and Poynting–Robertson drag, with a time-evolved,
optical-depth-dependent collisional grooming prescription. The model returns radial optical depth
profiles, grain-size distributions and thermal-emission SEDs.

The paper explores how disc observables respond to the host star (A-, F- and M-type), the minimum grain
size, the injected size-distribution exponent, the mass injection rate, belt location and width, radial
asymmetry and grain composition. It then applies the model to Fomalhaut (HD 216956) as a first test case,
fitting the broadband SED with MCMC and comparing the predicted radial surface-brightness profile with the
JWST/MIRI F2550W observation.

## Fomalhaut results are preliminary

The Fomalhaut section is a first application of Stardust, not a definitive model of the system, and the
results should be read with the following caveats:

- The best-fitting SED parameters (`v57`: s_min ≈ 15 µm versus s_blow ≈ 3.7 µm, q_inj ≈ 4.7) sit at the
  edge of the range reported for A-star discs. s_min and q_inj are partly degenerate, since both suppress
  the mid-infrared wing of the SED, and are best regarded as effective parameters of the present set-up
  (single grain composition, axisymmetric belt, simplified collisional prescription) rather than physical
  determinations.
- The comparison with the MIRI radial profile is a shape comparison with the flux renormalised, and uses
  a different minimum grain size from the SED best fit. A single model reproducing the SED and the
  resolved profile simultaneously has not yet been achieved.
- The reduced chi-squared of the SED fit (≈3.6) reflects heterogeneous photometric uncertainties across
  datasets and is not used as a convergence criterion.

A more in-depth treatment of Fomalhaut (multiple compositions, eccentric belt geometry, joint SED + image
fitting) is warranted and is planned as follow-up work.

## Note on the size-distribution exponent (p vs q)

The solver works with the number of grains **per bin on a logarithmic size grid**, so the exponent that
the code and the MCMC chain carry is

  dN / d ln s ∝ s^(−p)

whereas the exponent quoted in the paper and the debris-disc literature is

  dN / ds ∝ s^(−q),   with   q = p + 1.

Some variables in the scripts are still named `q` for historical reasons while holding `p`. All values
reported in the manuscript (e.g. the fiducial q = 3.5 and the Fomalhaut q_inj ≈ 4.7) are literature-style
q. When reading raw chain output or log files, add 1 to the chain exponent to recover q.

## Repository layout

```
StardustScenarios/        Parameter-study runs (Sections 3.1–3.6, Figures 1–10)
  Stardust_v3.py, Stardust_v4.py   scenario drivers
  *.lnk                            optical constants (astro-silicate, AS:carbon, AS:water-ice)
  *_photosphere.txt                stellar photosphere models
  AStar/ FStar/ MStar/             per-star figure outputs + blow-out / mass-loss tables
  q_Exponent_Evolution_AllStars_q3.5.pdf   Figure 4
  MassSweep_Ratios_AF.pdf                  Figure 6 (right panel)

HD216956/                 Fomalhaut analysis (Section 3.7, Figures 11–13)
  HD216956/Script and Input Files/   Stardust_HD216956_revcoll.py, photometry, photosphere,
                                     stellar/disc parameters, optical constants
  HD216956/v57/                      MCMC outputs: SED, optical-depth maps, MIRI comparison,
                                     chains/corner plots, radial profiles, collision diagnostics
  ImageAnalysis/                     JWST/MIRI F2550W radial-profile extraction, deprojection,
                                     ALMA and Herschel reference data
```

MCMC chain files (`*.h5`) are excluded by `.gitignore` because of their size; contact the first author
if you need them.

## Figure index

| Figure | File(s) |
|---|---|
| 1 | `StardustScenarios/{A,F,M}Star/Combined_prob_od_*.pdf` |
| 2 | `StardustScenarios/{A,F,M}Star/SED_radial_flux_forces_*.pdf` |
| 3 | `StardustScenarios/{A,F,M}Star/SEDs_smin_*.pdf` |
| 4 | `StardustScenarios/q_Exponent_Evolution_AllStars_q3.5.pdf` |
| 5 | `StardustScenarios/{A,F,M}Star/SED_radial_flux_q_*.pdf` |
| 6 | `StardustScenarios/{A,F}Star/SEDs_smin0.01_MassSweep_BoundUnbound_*.pdf`, `StardustScenarios/MassSweep_Ratios_AF.pdf` |
| 7 | `StardustScenarios/{A,F,M}Star/SED_radial_flux_rmean_*.pdf` |
| 8 | `StardustScenarios/{A,F,M}Star/SED_radial_flux_rwidth_*.pdf` |
| 9 | `StardustScenarios/{A,F,M}Star/SED_radial_flux_agaussian_*.pdf` |
| 10 | `StardustScenarios/{A,F,M}Star/SED_radial_comp_*.pdf` |
| 11 | `HD216956/HD216956/v57/SED_Star+disc_para_models_HD216956_80_niter10000_WIC_v57_Coll_sm_dfrac_q_lf.pdf` |
| 12 | `HD216956/HD216956/v57/Comb_prob_od_v57_HD216956_Coll_sm_dfrac_q_lf.pdf` |
| 13 | `HD216956/HD216956/v57/Fomalhaut_vs_Stardust_v57_Comparison_MIRI_MJy_sr_WIC_.pdf` |

The figure files are the versions in the accepted manuscript (December 2026, enlarged axis and tick
labels at the request of the journal).

## Citation

If you use this material, please cite the MNRAS paper above and the Stardust code repository.
