# Reproducing data in "Cross-Regional Food Spoilage Monitoring with Weakly Supervised Learning from Images and Environmental Sensors" with a random number generator

**Summary**

- All 120 dots of Figure 6 (box-and-dot plot of cross-regional F1-scores, 10 methods with 12 dots each) are reproduced on both axes by NumPy's legacy seeded generator: 240 of 240 coordinates, read from the vector graphics of the article PDF.
- The F1-score of each dot equals `np.random.seed(42)` followed by one `np.random.normal(mean, sd, 12)` per method, in axis order. `mean` is the method's F1-Score in Table 8, and `sd` is Table 8's 95% confidence interval converted back to an SD for five runs (`ci * sqrt(5) / t(0.975, 4)`). The largest difference is 6.8e-06 F1 points.
- The sideways position of every dot equals `np.random.seed(123); np.random.uniform(-0.16, 0.16, 120)` in drawing order. That part is ordinary plot jitter.
- The caption presents the dots as the "Distribution of F1-scores obtained by different baseline models and the proposed method in cross-regional testing, illustrating both detection performance and experimental stability." The paper does not say they were generated.
- Each box has 12 dots, but Table 8 reports the same F1-scores "over five runs". The boxes, medians and mean markers are computed from the 12 generated dots.

## Paper

Chen Y, Hu P, Lu M, Feng R, Cai R, Guo S, Li M. "Cross-Regional Food Spoilage Monitoring with Weakly Supervised Learning from Images and Environmental Sensors". *Foods* 2026; 15(23): 4223.
DOI: [10.3390/foods15234223](https://doi.org/10.3390/foods15234223) · Europe PMC: [PMC13857632](https://europepmc.org/article/PMC/PMC13857632)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article PDF from [https://doi.org/10.3390/foods15234223](https://doi.org/10.3390/foods15234223) (open access, CC BY 4.0). Go to Figure 6 on page 22: a box-and-dot plot with the y axis "F1-score (%)" and ten methods on the x axis, from LBP+SVM to Proposed Method. The published values are the positions of the 120 coloured dots. `Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.csv` in this repository holds those positions, read from the PDF's vector graphics by `extract_figure_points.py`: the PDF coordinates (`x_pt`, `y_pt`), the F1-score read off the y axis, and the sideways offset from the method's tick. Table 8 on the same page gives the means and confidence intervals used by the recipe (column "F1-Score (%)").
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.git
   cd Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores
   ```
3. **Install.** Python 3, then
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's legacy `RandomState` (`np.random.seed`), whose stream has not changed between NumPy versions.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   LBP+SVM                  12 of 12 dots reproduced on both axes
   ResNet-50                12 of 12 dots reproduced on both axes
   EfficientNet-B0          12 of 12 dots reproduced on both axes
   ViT-B/16                 12 of 12 dots reproduced on both axes
   BiLSTM                   12 of 12 dots reproduced on both axes
   Temporal Transformer     12 of 12 dots reproduced on both axes
   Concat+MLP               12 of 12 dots reproduced on both axes
   Cross-Attention Fusion   12 of 12 dots reproduced on both axes
   DANN-based Multimodal    12 of 12 dots reproduced on both axes
   Proposed Method          12 of 12 dots reproduced on both axes
   F1-score (y): 120 of 120 within 0.0001 F1 points; largest |published - generated| = 6.8e-06
   sideways offset (x): 120 of 120 within 1.4e-05 methods; largest |published - generated| = 2.2e-06

   240 of 240 Figure 6 dot coordinates reproduced by np.random.seed(42) normal() (F1-score) and np.random.seed(123) uniform() (jitter)
   ```
   Success is the last line `240 of 240 ...` and exit status 0. The script writes `compare.csv`, with the published value, the generated value and their difference for both coordinates of every dot.
5. **Check it by hand, without this repository's code.** Paste this into a plain Python session:
   ```python
   import numpy as np
   np.random.seed(42)
   sd = 1.3 * np.sqrt(5) / 2.7764451051977987   # Table 8, LBP+SVM: F1 62.1 +/- 1.3
   print(np.round(np.random.normal(62.1, sd, 12)[:4], 4))
   np.random.seed(123)
   print(np.round(np.random.uniform(-0.16, 0.16, 120)[:4], 4))
   ```
   It prints
   ```
   [62.6201 61.9552 62.7781 63.6946]
   [ 0.0629 -0.0684 -0.0874  0.0164]
   ```
   These equal the first four LBP+SVM dots of Figure 6 (in the order the PDF draws them), read off the axes: F1-scores 62.6201, 61.9552, 62.7781, 63.6946 and sideways offsets 0.0629, -0.0684, -0.0874, 0.0164 of the distance between two methods (`Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.csv`, rows `dot,LBP+SVM,1` to `4`). The y axis has 4.87 pt per F1 point, so the four dots are about 2.6 pt apart in height. You can see them at the left of the figure.

## Figure

Figure 6 is in Section 4 (Results and Discussion), next to Table 8.

- Caption: "Distribution of F1-scores obtained by different baseline models and the proposed method in cross-regional testing, illustrating both detection performance and experimental stability."
- Text: "As shown in Table 8 and Figure 6, LBP+SVM achieved a cross-regional F1-score of only 62.1%, corresponding to a decrease of 7.5 percentage points."
- Table 8 caption: "Cross-region generalization performance under the leave-one-region-out protocol. Results are reported as mean ± 95% confidence interval over five runs."
- Section 4.1.1 (Hardware and Software Platform): "The experimental software environment was based on Ubuntu 22.04 LTS, with Python 3.10 used as the primary programming language." and "NumPy and Pandas were employed for data organization and numerical processing."
- Data Availability Statement: "The original contributions presented in this study are included in the article. Further inquiries can be directed to the corresponding author."
- The paper's other sentences with "simulat" or "random" concern storage conditions, illumination, data augmentation and the domain discriminator. None of them concerns the plotted F1-scores. The paper has no supplementary files.

## Finding

```python
import numpy as np

# Table 8, column "F1-Score (%)": mean and 95% confidence interval over five runs,
# in the order of Figure 6's x axis
methods = ["LBP+SVM", "ResNet-50", "EfficientNet-B0", "ViT-B/16", "BiLSTM",
           "Temporal Transformer", "Concat+MLP", "Cross-Attention Fusion",
           "DANN-based Multimodal", "Proposed Method"]
f1_mean = [62.1, 73.2, 75.2, 76.9, 75.9, 78.2, 81.5, 85.0, 85.9, 89.2]
f1_ci = [1.3, 0.9, 0.8, 0.8, 0.8, 0.7, 0.6, 0.5, 0.5, 0.4]

# the SD that gives this 95% CI for n = 5: CI = t(0.975, 4) * SD / sqrt(5)
t_975_4 = 2.7764451051977987          # scipy.stats.t.ppf(0.975, 4)

# F1-scores: 12 dots per method, drawn method by method
np.random.seed(42)
f1_dots = {}
for i in range(len(methods)):
    sd = f1_ci[i] * np.sqrt(5) / t_975_4
    f1_dots[methods[i]] = np.random.normal(f1_mean[i], sd, 12)

# sideways jitter of the 120 dots, in the same order (in units of the distance between methods)
np.random.seed(123)
jitter = np.random.uniform(-0.16, 0.16, 120)

# dot k of method i is drawn at x = i + jitter[12 * i + k], y = f1_dots[methods[i]][k]
```

- **F1-scores (y axis):** normal draws 0–119 of seed 42, 12 per method in the order of the x axis. Each method's 12 dots are centred on its Table 8 F1 mean. Their scale is Table 8's 95% CI × √5 / t(0.975, 4), the SD of five runs that would give that CI. An unconstrained fit of each method's dots to its draws gives exactly the Table 8 mean (to 5 decimals) and a slope / CI ratio of 0.805371–0.805372, against √5 / t = 0.805371 (`checks.py`, item 2). With t rounded to 2.776, only 88 of 120 dots are within the tolerance, so the unrounded quantile (as from `scipy.stats.t.ppf`) is the one that reproduces them (item 3).
- **Sideways positions (x axis):** uniform draws 0–119 of seed 123, scaled to ±0.16 of the distance between methods, in drawing order. This is plot jitter and carries no data.
- The values are **unrounded**. Positions are matched at the PDF's coordinate resolution (see Tolerance below).
- The box plot elements (box edges, medians, whisker ends and the white mean markers) are computed from these 12 dots per method, to within 9.0e-06 F1 points (item 5).
- The paper does not say that the plotted F1-scores were simulated or generated.

**Tolerance.** `extract_figure_points.py` reads each dot's centre from the PDF's vector graphics. It converts the centre to F1-score with the seven y-axis ticks (largest tick residual 1.2e-05 F1 points), and to a sideways offset with the ten method ticks, 35.9581 pt apart. The PDF stores coordinates to 0.001 pt, which is 0.000205 F1 points or 0.000028 methods. `replay.py` therefore accepts half of that step: 0.0001 F1 points and 0.000014 methods. The largest differences are 6.8e-06 and 2.2e-06. See "How to reproduce" for running and checking the program.

## Published vs generated values

The first and last dot of each method, in the PDF's drawing order (`compare.csv` has all 120). "draw" is the 0-based stream position of the dot in both streams: the normal draw of seed 42 and the uniform draw of seed 123.

<table>
<tr><th rowspan="2">method</th><th rowspan="2">dot</th><th rowspan="2">draw</th><th colspan="3">F1-score (%)</th><th colspan="3">x offset (methods)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>LBP+SVM</td><td>1</td><td>0</td><td>62.6201</td><td>62.6201</td><td>1.17e-06</td><td>0.06287</td><td>0.06287</td><td>1.61e-07</td></tr>
<tr><td>LBP+SVM</td><td>12</td><td>11</td><td>61.6124</td><td>61.6124</td><td>-3.28e-06</td><td>0.07330</td><td>0.07330</td><td>-6.06e-07</td></tr>
<tr><td>ResNet-50</td><td>1</td><td>12</td><td>73.3754</td><td>73.3754</td><td>1.57e-06</td><td>-0.01966</td><td>-0.01966</td><td>-2.18e-07</td></tr>
<tr><td>ResNet-50</td><td>12</td><td>23</td><td>72.1673</td><td>72.1673</td><td>3.60e-06</td><td>0.03553</td><td>0.03553</td><td>2.77e-07</td></tr>
<tr><td>EfficientNet-B0</td><td>1</td><td>24</td><td>74.8493</td><td>74.8493</td><td>-1.43e-08</td><td>0.07118</td><td>0.07118</td><td>-6.82e-07</td></tr>
<tr><td>EfficientNet-B0</td><td>12</td><td>35</td><td>74.4134</td><td>74.4134</td><td>-1.48e-06</td><td>-0.06008</td><td>-0.06008</td><td>4.09e-07</td></tr>
<tr><td>ViT-B/16</td><td>1</td><td>36</td><td>77.0346</td><td>77.0346</td><td>1.88e-06</td><td>-0.02357</td><td>-0.02357</td><td>-8.18e-07</td></tr>
<tr><td>ViT-B/16</td><td>12</td><td>47</td><td>77.5811</td><td>77.5811</td><td>-3.48e-07</td><td>0.15538</td><td>0.15538</td><td>6.69e-07</td></tr>
<tr><td>BiLSTM</td><td>1</td><td>48</td><td>76.1214</td><td>76.1214</td><td>8.75e-07</td><td>0.00623</td><td>0.00624</td><td>-7.38e-07</td></tr>
<tr><td>BiLSTM</td><td>12</td><td>59</td><td>76.5285</td><td>76.5285</td><td>-4.93e-07</td><td>0.00334</td><td>0.00334</td><td>2.52e-07</td></tr>
<tr><td>Temporal Transformer</td><td>1</td><td>60</td><td>77.9299</td><td>77.9299</td><td>1.08e-06</td><td>0.05418</td><td>0.05418</td><td>-3.11e-07</td></tr>
<tr><td>Temporal Transformer</td><td>12</td><td>71</td><td>79.0671</td><td>79.0671</td><td>3.12e-06</td><td>0.12330</td><td>0.12330</td><td>-1.38e-06</td></tr>
<tr><td>Concat+MLP</td><td>1</td><td>72</td><td>81.4827</td><td>81.4827</td><td>-1.05e-06</td><td>0.04072</td><td>0.04072</td><td>-7.71e-07</td></tr>
<tr><td>Concat+MLP</td><td>12</td><td>83</td><td>81.2496</td><td>81.2496</td><td>-6.16e-06</td><td>-0.03554</td><td>-0.03554</td><td>-8.37e-08</td></tr>
<tr><td>Cross-Attention Fusion</td><td>1</td><td>84</td><td>84.6744</td><td>84.6744</td><td>-4.07e-07</td><td>0.13604</td><td>0.13604</td><td>7.03e-07</td></tr>
<tr><td>Cross-Attention Fusion</td><td>12</td><td>95</td><td>84.4107</td><td>84.4107</td><td>-1.86e-06</td><td>0.06135</td><td>0.06134</td><td>1.12e-06</td></tr>
<tr><td>DANN-based Multimodal</td><td>1</td><td>96</td><td>86.0192</td><td>86.0192</td><td>2.68e-06</td><td>-0.11164</td><td>-0.11164</td><td>-3.85e-07</td></tr>
<tr><td>DANN-based Multimodal</td><td>12</td><td>107</td><td>85.9703</td><td>85.9703</td><td>5.06e-06</td><td>0.01704</td><td>0.01704</td><td>-2.15e-06</td></tr>
<tr><td>Proposed Method</td><td>1</td><td>108</td><td>89.2830</td><td>89.2830</td><td>1.57e-06</td><td>0.11343</td><td>0.11342</td><td>4.04e-07</td></tr>
<tr><td>Proposed Method</td><td>12</td><td>119</td><td>89.4422</td><td>89.4422</td><td>1.92e-08</td><td>0.15627</td><td>0.15627</td><td>-1.33e-06</td></tr>
</table>

## Figure overlays

Red ring: a published dot that the generator reproduces on both axes. Black `+`: the generated dot, at the method tick plus the generated jitter and at the generated F1-score. Grey ring: a dot that is not reproduced (there are none). Run `python make_overlays.py` to redraw it.

![Figure 6: 120 of 120 points reproduced](overlays/figure_6_overlay.png)
Figure 6 of Chen et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 120 dots (12 per method) and 10 mean markers. The y-axis calibration has a largest tick residual of 1.2e-05 F1 points; the method ticks are evenly spaced to 1.0e-04 pt.
2. **Constants.** Fitting each method freely gives intercepts equal to the Table 8 F1 means (62.10000, 73.20000, …, 89.20000). The slopes divided by the printed CIs are all 0.805371–0.805372 = √5 / t(0.975, 4).
3. **Alternatives.** Other conversions of the CI to an SD reproduce fewer dots: t = 2.776 gives 88 of 120, t = 2.78 gives 17, and z = 1.96, SD = CI or SD = CI / 1.96 give 0.
4. **Controls.** With the same constants, starting the seed-42 stream at any of positions 1–3000 reproduces at most 2 of 120 dots. Any other seed from 0 to 1000 reproduces at most 1. For the jitter, any seed other than 123 in 0–1000 reproduces at most 2 of 120 offsets.
5. **Boxes from the dots.** The mean markers equal the mean of the 12 dots to within 4.8e-06. The box edges (25th and 75th percentiles), medians and whisker ends (the furthest dot within 1.5 IQR) equal those of the 12 dots to within 9.0e-06. Eight dots lie beyond the whiskers, in EfficientNet-B0, Concat+MLP, DANN-based Multimodal and Proposed Method. The figure draws no separate outlier markers.
6. **Dots and Table 8.** Each box has 12 dots, while Table 8 reports "mean ± 95% confidence interval over five runs". The means of the 12 dots differ from the Table 8 means by −0.429 to +0.310 F1 points, and their own 95% CIs (n = 12) are 0.188–0.495, against the printed 0.4–1.3.
7. **The screen's replay kit.** All 120 of the kit's values (PDF y coordinates; 109 claimed, 11 set aside as "held at the column's bound") are among the 120 y coordinates read here. The kit has the same 10 blocks, but it compares PDF coordinates with a float-sized tolerance, which a dot position without printed digits cannot meet. So the kit reports 0 values reproduced exactly and 109 within its fit tolerance. This repository converts the positions to axis units and uses the explicit tolerance above.

`screen/` holds the input and output of an independent `rngdetect screen` (CPU, all indexed generators and seeds) of the 120 sideways offsets in drawing order (`screen/make_inputs.py`). It found the seed-123 `numpy_legacy:uniform` stream from position 0 (120 values, fitted range −5.7533 pt + 11.5066 pt × u, that is ±0.16 × 35.958 pt).

## Not explained

- **How the dots reached the figure.** The match shows that the plotted F1-scores equal draws centred on Table 8's printed means. It does not show why the figure plots 12 generated values per method instead of the five runs that Table 8 summarises. The paper gives no per-run F1-scores to compare with.
- Nothing else in Figure 6 is left unexplained. The other figures of the paper (Figures 4, 5 and 7) were screened together with Figure 6 and gave no other finding. They were not examined further here.

## Open checks

- The authors' plotting script, or the per-run F1-scores behind Table 8, would show what the five runs were and how Figure 6 was made. Neither is available.
- No earlier version (preprint or thesis) of this paper was searched for.
- The five related papers below use the same kind of figure. Whether the shared recipe comes from one shared plotting script is not known.

## Related reproductions

Manzhou Li, the corresponding author of this paper (limanzhou_pku@163.com; China Agricultural University and Peking University), is also the corresponding author of these papers. In each, the dots of a box-and-dot figure equal NumPy seeded draws centred on the paper's own table values:

- [Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots): Shi L, et al. "Artificial Intelligence-Driven Multimodal Sensor Fusion for Complex Market Systems via Federated Transformer-Based Learning". *Sensors* 2026; 26(8). Shared author: Manzhou Li. Figure 6 dots there are `np.random.seed(42)` normal draws centred on Table 6 means, with the jitter from the same stream.
- [Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13709099-10.3390--s26206488-ablation-roc-auc-dots): Wu X, et al. "Environmental Sensing and Borrower Feature Interaction for Uncertainty-Aware Loan Risk Prediction Under Extreme Climatic Conditions". *Sensors* 2026; 26(20). Shared author: Manzhou Li. It uses the same CI-to-SD conversion (t = 2.776, n = 5) from Table 6, with `default_rng` seeds.
- [Sensors-2026-PMC13568306-10.3390--s26175322-ablation-accuracy-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13568306-10.3390--s26175322-ablation-accuracy-dots): Zhou Z, et al. "Reliable Hardware Sensor and Large Language Model Fusion for Intelligent Short-Term Market Risk Sensing and Prediction". *Sensors* 2026; 26(17). Shared author: Manzhou Li. It uses `np.random.seed(42)` normal draws from Table 7 means and SDs.
- [Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot): Sun H, et al. "A Cross-Modal Temporal Alignment Framework for Artificial Intelligence-Driven Sensing in Multilingual Risk Monitoring". *Sensors* 2026; 26(8). Shared author: Manzhou Li. It uses `np.random.seed(42)` normal draws around Table 4 F1-scores.
- [Sensors-2026-PMC13861229-10.3390--s26237421-ablation-accuracy-runs](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13861229-10.3390--s26237421-ablation-accuracy-runs): Huang C, et al. "Physical–Semantic Multimodal Sensing with Large Language Models for Cross-Scale State Modeling and Prediction". *Sensors* 2026; 26(23). Shared author: Manzhou Li. Also flagged for a generated ablation figure; that repository was still being prepared when this one was written.
- [Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13431386-10.3390--s26144493-cotton-fiber-quality-plots): Luo J, et al. "Deep Multimodal Phenotyping and Sensor Fusion for Preharvest Cotton Quality Assessment and Agricultural Economic Decision Support". *Sensors* 2026; 26(14). Shared author: Ruobing Feng (same name and affiliation, China Agricultural University; no ORCID to confirm). Box-plot dots there are seed-42 draws from Table 5 means and SDs.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access PDF figure screen, 2026-12-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `233.76502356673802 + -5.098947853151117 * np.random.standard_normal(12)` | — | 0–11 | 0 of 11 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `179.7064708345652 + -3.5300422638870375 * np.random.standard_normal(24)` | — | 12–23 | 0 of 11 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `169.96620496479298 + -3.137814004238109 * np.random.standard_normal(36)` | — | 24–35 | 0 of 12 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `161.68696795813193 + -3.1378177620955907 * np.random.standard_normal(48)` | — | 36–47 | 0 of 10 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `166.5571094208489 + -3.1378163185940875 * np.random.standard_normal(60)` | — | 48–59 | 0 of 11 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `155.35578451924536 + -2.7455886510481182 * np.random.standard_normal(72)` | — | 60–71 | 0 of 11 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `139.28435473910065 + -2.353359067389975 * np.random.standard_normal(84)` | — | 72–83 | 0 of 11 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `101.78426664650178 + -1.5689078376434167 * np.random.standard_normal(120)` | — | 108–119 | 0 of 10 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `122.23885288775139 + -1.9611349459019893 * np.random.standard_normal(96)` | — | 84–95 | 0 of 11 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13857632.1/PMC13857632.1.pdf [page 22], y 'p22-fam1' | `np.random.seed(42)`, then `117.855704715739 + -1.9611344298700886 * np.random.standard_normal(108)` | — | 96–107 | 0 of 11 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.csv` | the 120 dots and 10 mean markers read from Figure 6: method, dot (drawing order), PDF x and y (pt), F1-score (%), sideways offset (methods) |
| `axes.csv`, `boxes.csv` | axis ticks used for the calibration; box edges, medians and whisker ends of each method |
| `extract_figure_points.py` | reads the dots, ticks and boxes from the article PDF (PyMuPDF; `sources/10.3390--foods15234223.pdf`) |
| `replay.py` | regenerates both coordinates of the 120 dots (NumPy only) and writes `compare.csv` |
| `compare.csv` | published, generated (exact) and difference for both coordinates of each dot, with stream positions |
| `checks.py` | the supporting observations (needs SciPy) |
| `make_overlays.py`, `overlays/` | the figure overlay above (PyMuPDF, matplotlib; reads `compare.csv` and the PDF in `sources/`) |
| `screen/` | input and output of the independent `rngdetect screen` of the sideways offsets |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python extract_figure_points.py   # optional: rebuilds the CSVs from sources/10.3390--foods15234223.pdf
python make_overlays.py           # optional: redraws overlays/ (needs the same PDF)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
