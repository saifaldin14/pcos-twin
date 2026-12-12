# Model description

All quantitative results quoted for this model are generated from code: calibration fit in
`data/derived/reference_fit_report.json`, population fit in `data/derived/vpop_summary.json`, validation in
`data/derived/validation_report.json`, sensitivity in `data/derived/sensitivity.json`. `docs/RESULTS.md` renders
them (`python scripts/export_results.py`), and `docs/PARAMETERS.md` lists every parameter with its basis and
source (`python scripts/export_parameters.py`).

## State and time scale

Time is in days. The state holds 24 scalar variables (pituitary LH and FSH reserve and serum pools, oestradiol,
progesterone, inhibin, total testosterone, SHBG, AMH, GnRH pulse frequency, surge-generator activity and
refractoriness, three corpus luteum compartments, body weight, cumulative ovulation and six drug states) and the
diameters of a 60-slot follicle cohort. A soft mask applies the patient's recruitable pool size, so pool size is a
continuous parameter. Integration uses Diffrax Tsit5 with adaptive steps (relative tolerance 1e-5, maximum step
0.25 day) in 64-bit precision.

## Mechanisms

**GnRH frequency.** f relaxes toward f_min + (f_max - f_min) / (1 + g), where the feedback strength
g = fb_gain x (1 / (1 + (FT/K_FT)^2)) x (P4 / K_P4 + E2 / K_E2 + COCP term). The PCOS neuroendocrine defect is a
reduced fb_gain and the androgen block of progesterone feedback (Moore 2025; Cotellessa 2026).

**Gonadotropins.** Each hormone has a reserve pool R and a serum level X: dR/dt = synthesis - release x R and
dX/dt = release x R - clearance x X. LH synthesis rises with oestradiol (steep Hill function) and with pulse
frequency and falls with progesterone; FSH synthesis falls with inhibin, oestradiol, progesterone and high
frequency. In the calibrated reference the pre-ovulatory LH rise is produced mainly by oestradiol-stimulated
synthesis into the reserve pool; the excitable surge generator remains available but contributes little.

**Follicles.** Growth of follicle i needs FSH above a threshold
theta_i = theta_FSH (1 + spread sqrt(rank_i)) (1 + a_AMH AMH/(K + AMH)) (1 - phi h(s_i)) (1 + a_arrest A(androgen) sigma(s_i)),
combining rank, AMH-induced resistance, size-dependent selection and androgen arrest past about 7 mm. Large
FSH-selected follicles also respond to LH. Without support follicles regress to the recruitable size. Ovulation
is a smooth rupture flux gated by LH and follicle size that feeds a three-compartment corpus luteum chain.
Progesterone withdraws growth support during the luteal phase.

**Steroids and AMH.** Oestradiol is produced by granulosa mass (sixth power of diameter) times FSH- and
AMH-dependent aromatase activity and by the corpus luteum. Ovarian testosterone is produced by theca mass with LH
and insulin drives and an intrinsic theca activity parameter; adrenal production is constant. AMH is produced by
follicles below 9 mm, increases with intra-ovarian androgen and clears with a 27.6 h half-life.

**Liver and metabolism.** SHBG synthesis is suppressed by insulin and raised by oestrogens and by a COCP; free
testosterone follows the Vermeulen mass-action equation. Fasting glucose and insulin solve a Topp-type steady
state; metabolic insulin sensitivity scales inversely with body weight and rises with metformin, inositol and
GLP-1 receptor agonism; theca insulin sensitivity is a separate parameter.

**Drugs.** Metformin and inositol act through insulin sensitivity (metformin also lowers hepatic glucose output);
letrozole is given in 5-day courses from day 3 of each 30-day treatment cycle with a 2-day half-life and inhibits
aromatase; GLP-1 receptor agonism lowers the weight target; a COCP raises steroid feedback, suppresses
gonadotropin synthesis, raises SHBG and blocks ovulation throughout treatment; a GnRH antagonist reduces
gonadotropin release.

## Calibration

`calibrate/reference.py` defines 22 reference-cycle targets and PCOS archetype constraints, each with a value,
scale and side; `scripts/calibrate_reference.py` fits 39 structural parameters by CMA-ES. The registry holds the
accepted fit, obtained with an earlier version of this objective that lacked the cohort-size and letrozole
constraints; the androgen-arrest amplitude and half-point (`a_arrest`, `K_arrest`) were then set by a manual scan
so that the reference and background-trait twins cycle and the PCOS archetypes do not. A full refit with the
current objective did not converge within the available compute (see limitations).
`scripts/calibrate_reference.py --evaluate-only` regenerates the per-target report for the registry values.

The population step samples ten patient parameters from lognormal priors and body size from NHANES, simulates
each woman, records labs on a random day, and rakes the weights so that the distribution of testosterone, SHBG,
AMH, LH, FSH, insulin and BMI over NHANES quantile bins matches the survey-weighted NHANES distribution.

## Lock-in score

For each twin: integrate to the long-run state; restart from mixtures with six reference-cycle states at five or
six mixing fractions; record sustained cycling (two or more ovulations in the last 90 of 150 days) and ovulation
yield (ovulations divided by the number a 28-day cycle would give). The regime and the basin-boundary position
come from the cycling pattern; the lock-in score is one minus the mean yield.

## Known limitations

These follow from the fit report and the intervention screens and are the main targets for the next model
revision.

1. **Single effective follicle.** The fitted FSH-threshold spread lets only the lowest-threshold follicle grow in
   each cycle (`cohort_5mm` target missed). Follicle counts and AMH therefore reflect the recruitable pool size
   rather than wave dynamics.
2. **Anovulatory state.** In PCOS archetypes the leading follicle stalls at a pre-ovulatory size with
   oestradiol too low to trigger the surge, rather than arresting at 5-9 mm as on ultrasound.
3. **Ovulation induction.** Because anovulation arises from oestradiol insufficiency of a stalled follicle,
   aromatase inhibition does not induce ovulation in the archetypes and can disrupt cycling near the boundary.
   The letrozole benchmark is expected to fail until limitations 1 and 2 are resolved.
4. **Surge amplitude and luteal progesterone** are below their targets in the fitted reference.
5. **Metabolism** is a fasting steady state; post-prandial dynamics, adiposity distribution and age are not
   modelled, and ageing is represented only by pool size in the validation.
6. **NHANES** has no measure of cycle regularity or ultrasound, so PCOS is never labelled in the data; Rotterdam
   features are scored on the virtual population with model-based definitions.
7. **Identification** uses a neural surrogate trained on the prior library; posterior draws are re-simulated
   with the full model, but posterior accuracy depends on surrogate accuracy (validation R2 in the population
   summary).
