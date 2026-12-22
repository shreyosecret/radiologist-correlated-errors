# When Two Readers Fail Together

**Correlated human and AI errors in breast screening**

Shreyo Ghosh and Christopher Dass, Rutgers University–New Brunswick

Code for a poster being prepared for the 2027 BMIHAI Symposium, *Ethical++ Artificial Intelligence*. Not yet submitted or peer reviewed.

## The idea in one paragraph

AI is increasingly used as a second reader of screening mammograms, to catch the cancers a radiologist misses. A second reader only helps if it misses *different* cancers. We derive how the benefit of a second reader shrinks as the correlation of the two readers' misses (ρ, the phi coefficient among cancers) rises, recover ρ from published radiologist-versus-AI results in three screening studies, and examine case-level reads from two public datasets. Radiologist and AI misses were correlated in every study (pooled ρ ≈ 0.48), about as strongly as two radiologists' (0.53). In the Swedish study this removed about 39% of the sensitivity gain expected under independence. A second radiologist lost 49% in the same study, although that reader could see the first read. False alarms behave differently: on 199,877 exams with no cancer found, radiologist and AI false alarms overlapped much less (0.39) than two radiologists' (0.67).

## Model

For miss rates m_H, m_A and miss correlation ρ:

```
P(both miss) = m_H·m_A + ρ·s,      s = sqrt(m_H(1 − m_H) · m_A(1 − m_A))
Gain (either reader flags) = m_H(1 − m_A) − ρ·s
```

`src/model.py` also has the arbiter (consensus) version, the Fréchet bound on ρ and the automation-bias break-even condition.

## Repository layout

| File | What it does |
|---|---|
| `src/model.py` | Closed-form formulas |
| `src/published_reconstruction.py` | Rebuilds each study's 2×2 miss table from published totals (Salim 2020, Kwon 2024, Kühl 2024); bootstrap CIs; random-effects pooling (DerSimonian–Laird, REML, Hartung–Knapp); tetrachoric ρ; the 39% loss, US-prevalence scaling, arbiter gain, automation-bias break-even; simulation check of the gain code |
| `src/case_level.py` | Case-level reads: CSAW-CC (two radiologists; as recorded, reweighted to Salim's interval-cancer share, and by breast density) and PRAIM (first reader vs AI "normal" tag) |
| `src/false_alarms.py` | Overlap of false alarms on 199,877 PRAIM exams with no cancer found (two radiologists vs radiologist + AI, stricter AI, subgroups, screening units), the Stockholm rebuild from Salim 2023, and AI rescue of missed cancers by age and density; draws poster Figures 4 and 5 |
| `src/figures.py` | Draws poster Figures 1 to 3, plus the automation-bias and case-level figures (now only in the explainer) |
| `data/README.md` | Where to download the two public datasets |

## How to run

```bash
pip install -r requirements.txt

# 1. Published-data analysis (no download needed)
python src/published_reconstruction.py

# 2. Case-level check (download the CSVs into data/ first; see data/README.md)
python src/case_level.py data/CSAW-CC_breast_cancer_screening_data.csv data/praim.csv

# 3. False alarms and rescue by group (needs praim.csv; about three minutes)
python src/false_alarms.py data/praim.csv

# 4. Other figures
python src/figures.py
```

Results are written to `results/` and figures to `figures/`. Run the scripts from the repository's top folder.

## False alarms and rescued cancers (exploratory)

Overlap is the latent (tetrachoric) correlation, which adjusts for how often each reader flags.

| Errors | Two radiologists | Radiologist + AI |
|---|---|---|
| False alarms, Germany (PRAIM, 199,877 exams, AI not shown) | 0.67 (0.65–0.68) | 0.39 (0.38–0.41) |
| Same, separate stricter AI model | 0.67 (0.65–0.68) | 0.35 (0.33–0.37) |
| False alarms, Stockholm (Salim 2023) | 0.90 (0.87–0.92) | 0.34 (0.24–0.42) |
| Misses, Stockholm (Salim 2023) | 0.83 (0.77–0.89) | 0.73 (0.64–0.81) |

| Radiologist 1's missed cancers caught by | Under 55 | 55 and over | Dense | Non-dense |
|---|---|---|---|---|
| AI | 36% (32/88) | 64% (48/75) | 43% (45/104) | 59% (35/59) |
| Second radiologist | 28% (25/88) | 53% (40/75) | 34% (35/104) | 51% (30/59) |

These analyses were chosen after seeing the data and were not preregistered. Because a second radiologist shows the same age gap as AI, harder cancers may explain it.

## Main results

| Quantity | Value |
|---|---|
| ρ, Salim / Kwon / Kühl | 0.45 / 0.39 / 0.51 |
| Pooled ρ (DerSimonian–Laird) | 0.48 (95% CI 0.42–0.53), I² ≈ 33% |
| Pooled ρ, Hartung–Knapp interval | 0.36–0.60 |
| Pooled latent (tetrachoric) ρ | 0.71, I² = 0% |
| Two radiologists (Salim) | 0.53 (0.46–0.61) |
| Salim: combined sensitivity observed vs if independent | 88.6% vs 95.9% (39% of predicted gain lost) |
| Salim, second radiologist instead of AI | +9.2 of 18.1 predicted points (49% lost), versus +11.2 of 18.5 with AI |
| Extra cancers per 1,000 US screens (modeled, BCSC prevalence 5.9/1,000) | 0.66 vs 1.09 |
| Break-even AI accuracy, very experienced reader 80% accurate alone (Dratsch 2023) | 93.8% |
| CSAW-CC two-radiologist ρ, as recorded (36% interval cancers) | 0.74 (0.68–0.79) |
| CSAW-CC two-radiologist ρ, reweighted to 16% interval cancers | 0.59 (0.52–0.66) |
| CSAW-CC both-miss rate, dense vs non-dense | 41% vs 20% as recorded; 14.5% vs 13.4% reweighted |
| CSAW-CC ρ, dense vs non-dense | 0.78 vs 0.66 as recorded; 0.59 vs 0.58 reweighted |
| PRAIM radiologist vs AI ρ, screen-detected cancers, AI not shown | 0.12 (0.04–0.21) |

### The interval-cancer share largely sets ρ

Reweighting CSAW-CC to different interval-cancer shares gives:

| Share | 5% | 10% | 16% (Salim) | 25% | 36% (as recorded) |
|---|---|---|---|---|---|
| ρ | 0.30 | 0.47 | 0.59 | 0.68 | 0.74 |

So the agreement between 0.59 and the 0.53 rebuilt from Salim is partly built in. It is not a validation.

Bootstrap interval endpoints can move by about ±0.01 between runs and versions.

## Limitations

- The pooled estimate rests on three studies, rebuilt from published totals rather than reader-level data.
- ρ depends on operating points and case mix; the latent version assumes bivariate normal scores.
- Follow-up differs: Salim and Kwon count cancers within 12 months, Kühl within 24, and CSAW-CC interval cancers run to about 24.
- In CSAW-CC, 135 of 791 eligible cancer exams lacked a read and were excluded (129 screen-detected, 6 interval).
- The CSAW-CC breast-density comparison uses two radiologists. Human–AI results by subgroup rest on one Stockholm paper's counts.
- At the Stockholm hospital the second reader could see the first read, which can inflate two-radiologist overlap. In PRAIM the two reads were independent.
- PRAIM radiologists chose when to use the AI viewer, so exams without it are not a random sample. Results held in reader pairs that rarely used it.
- "No cancer found" in PRAIM means none found at screening.
- No systematic search was done for earlier work that estimates the same quantity.
- The gain model covers misses only; false alarms are measured separately.
- CSAW-CC has no AI reads and comes from the same Stockholm program as Salim, so patients may overlap. PRAIM contains screen-detected cancers only, so its ρ is affected by selection bias and is not comparable with cohorts that include interval cancers. Its AI "normal" tag is a triage label used as a proxy for an AI miss.
- The automation-bias result comes from one reader study (5 very experienced readers, no unaided arm).

## AI use

The core idea extends S. Ghosh's earlier framework for correlated verifier errors (Ghosh 2026, doi:10.31224/8787). Claude (Anthropic) suggested applying it to breast screening, chose the methods and source studies, and wrote the analysis code, figures and text. S. Ghosh selected and directed the work. Both authors independently checked the results and statistics, approved the final version, and are responsible for the content.

## References

1. Salim M et al. External evaluation of 3 commercial AI algorithms for independent assessment of screening mammograms. *JAMA Oncol* 2020;6:1581.
2. Kwon MR et al. *Breast Cancer Res* 2024;26:68.
3. Kühl J et al. *Eur Radiol* 2024;34:3935.
4. Salim M et al. Differences and similarities in false interpretations by AI CAD and radiologists in screening mammography. *Br J Radiol* 2023;96:20230210. doi:10.1259/bjr.20230210.
5. Dratsch T et al. Automation bias in mammography. *Radiology* 2023;307:e222176.
6. Lehman CD et al. National performance benchmarks for modern screening digital mammography. *Radiology* 2017;283:49.
7. Strand F. CSAW-CC (mammography) dataset. Swedish National Data Service, 2022. doi:10.5878/45vm-t798.
8. Eisemann N et al. PRAIM study. *Nat Med* 2025;31:917. Data: doi:10.5061/dryad.zs7h44jgn.
9. Ghosh S. Correlated verifier errors in counter-UAS perception. engrXiv preprint, 2026. doi:10.31224/8787.

## License

Code: MIT (see `LICENSE`). The datasets keep their own terms (see `data/README.md`).

Contact: sg2597@scarletmail.rutgers.edu
