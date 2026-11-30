# Dual-Source Fingerprint Verification in Full-Frame Blends of AI-Generated Images

We study when we can verify both registered source image IDs from a blend that mixes the two sources at every pixel. We report exact-pair recovery, abstention and false attribution. We use two independently generated images from PixArt-Sigma 512 and Stable Diffusion 2.1 Base for the main comparison and report same-generator controls separately.

![Dual-source verification workflow](figures/figure_01_verification_flow.png)

*Figure 1. We follow one recorded development example from the component images and their blend to gallery registration, candidate ranking, fitted pair and thresholded decision. [Vector figure](figures/figure_01_verification_flow.pdf).*

| First registered source | Second registered source | Full-frame 50:50 blend |
| --- | --- | --- |
| ![PixArt source from the illustrated case](examples/source_a.png) | ![Stable Diffusion source from the illustrated case](examples/source_b.png) | ![Full-frame blend from the illustrated case](examples/blend_50_50.png) |

## 1. Verification protocol

We blend 512 × 512 RGB sources using one proportion across all pixels and channels and round to the nearest 8-bit value with ties to even. We search a 64-image gallery per case, drawing background candidates from a shared pool of 128 distractors. We return two distinct IDs or abstain. We count a returned pair as false attribution whenever at most one actual source is registered.

| Rule | Search condition | Acceptance score |
| --- | --- | --- |
| B0 | We take the top two SSCD cosine ranks. | Second-ranked cosine similarity |
| B1 | We fit pairs inside the SSCD top five. | Best single-source RMSE minus twice the selected pair RMSE |
| B2 | We fit any pair with at least one ID in the SSCD top five. | Same pair score as B1 |
| B3 | We fit any pair with at least one ID in the pooled-RGB top five. | Same pair score as B1 |

We fit blend weights by projection in pooled RGB space and accept only scores strictly above the method's calibrated threshold. We lock thresholds before independent evaluation. B1 and B2 share descriptors and pair scores, and each has its own acceptance threshold. We use correct-pair selection before thresholding to isolate the search step.

## 2. Original independent evaluation

We evaluated 2,775 positive pairs and 971 negative cases. We used one assigned 90:10 orientation per pair for the original hypothesis tests, one-sided exact McNemar tests with Holm adjustment, and a simultaneous 1% false-attribution requirement.

| Hypothesis | Comparison | Recovery difference, pp | 95% CI, pp | Interpretation |
| --- | --- | ---: | --- | --- |
| H1 | B2 minus B1 at 90:10 | −28.36 | [−31.78, −24.86] | Opposite direction |
| H2 | B2 minus B3 at 90:10 | 0.00 | [−0.16, 0.16] | Identical decisions in this comparison |
| H3 | B2 at 50:50 minus B2 at 90:10 | +68.65 | [66.47, 70.61] | Supported |

<img src="figures/figure_02_recovery_by_mix.png" alt="Original recovery by blend proportion" width="60%">

*Figure 2. We report recovery by method and ratio and split the B2 results by prompt match. The curves include both blend orientations. We use one preassigned orientation for the original 90:10 tests.*

## 3. Revised H1 and controls

We tested revised H1 on 7,950 new positive pairs and 1,482 negative cases. We paired both methods and both orientations at 25% and 10% weaker-source contribution. We calculated one interaction per original pair and used the independent RGB test as the primary analysis. We used JPEG quality 85 with 4:2:0 subsampling and a central 384 × 384 crop resized to 512 × 512 as supplementary controls.

| Input | B2−B1 at 25%, pp | B2−B1 at 10%, pp | Interaction, pp [95% CI] | B1 events / upper bound | B2 events / upper bound |
| --- | ---: | ---: | --- | --- | --- |
| RGB | +14.40 | −26.22 | +40.62 [38.26, 42.98] | 1 / 0.461% | 0 / 0.323% |
| JPEG | +19.86 | +12.09 | +7.77 [5.21, 10.32] | 1 / 0.461% | 0 / 0.323% |
| Crop | −4.35 | −0.45 | −3.90 [−4.92, −2.88] | 14 / 1.735% | 5 / 0.901% |

![Street-sweeper and glacier blends with RGB calibration contrasts](figures/figure_03_calibration.png)

*Figure 3. We trace the same street-sweeper and glacier pair through both calibrations. At 10% sweeper contribution, B2 abstained under the primary calibration and returned the correct pair under the alternative calibration. We show the paired recovery contrasts and confidence intervals across all 7,950 test pairs. [Figure PDF](figures/figure_03_calibration.pdf).*

We found support for revised H1 at the locked RGB thresholds. At 10% weaker-source contribution, B2 selected 7,168 more true pairs than B1 before thresholding. B2 rejected 11,337 of its correct selections and B1 rejected none, leaving B2 with 4,169 fewer correct returns. In 11,251 of those rejections, the best single-source error was already at or below the B2 threshold. In the remaining 86, the pair residual penalty brought the score below the threshold. On unaligned crops at the same contribution, correct selection before thresholding fell from 3,293 for B1 to 906 for B2.

Both rules met the 1% false-attribution criterion on mixed RGB negatives under both calibrations. We separately evaluated 2,504 blends with exactly one source registered. At the locked RGB thresholds, only B2 met the criterion in that cohort.

| Input | B1 false attributions / upper bound | B2 false attributions / upper bound |
| --- | --- | --- |
| RGB | 18 / 1.234% | 5 / 0.534% |
| JPEG | 11 / 0.870% | 13 / 0.976% |
| Crop | 26 / 1.632% | 8 / 0.706% |

![A camera and woodpecker blend alongside false-attribution rates and risk bounds](figures/figure_04_partial_registration.png)

*Figure 4. We illustrate an RGB query with only the camera registered. B1 returned the camera and an unrelated owl, while B2 abstained. We compare observed false-attribution rates and simultaneous one-sided 95% upper bounds for the mixed negatives and the one-registered-source blends. [Figure PDF](figures/figure_04_partial_registration.pdf).*

In the same-generator controls at the assigned 90:10 proportion, B2 recovered 2 to 69 of 163 pairs per stratum. We report these results separately from the main cross-generator comparisons.

In the known central-crop control, we held the query and shortlist fixed and aligned gallery pixels before pair scoring. B2 recovered 384 of 384 pairs at each tested proportion in that subset.

![The central crop and its matched gallery coordinates with correct-pair selection counts](figures/figure_05_crop_alignment.png)

*Figure 5. We apply the query's known central crop to the gallery before fitting pairs. We compare the selected partner for the glacier and count correct B2 selections before thresholding for the same 384 pairs at each of four blend proportions. [Figure PDF](figures/figure_05_crop_alignment.pdf).*

| Input | Change in interaction due to input, pp [95% CI] | Change due to recalibration, pp [95% CI] |
| --- | --- | --- |
| JPEG | +2.57 [−0.16, 5.30] | −35.42 [−38.57, −32.27] |
| Crop | −40.62 [−44.09, −37.14] | −3.90 [−5.83, −1.97] |

## 4. Data and analysis

We provide the case assignments, source metadata, recorded per-query scores, calibration and sample-size records, analysis code and selected images.

| Artifact | Content |
| --- | --- |
| [Original evaluation](data/original/) | Development, calibration and independent assignments and scores, original tests, locked thresholds and sample plan |
| [Revised evaluation](data/revised/) | Revised assignments and scores, sample-size and calibration records, partial-registration and same-generator controls, and aligned-crop records |
| [Condition-level metrics](tables/table_05_condition_metrics.csv) | Original-study counts by search method, blend condition and prompt relationship |
| [Scoring implementation](fingerprint_blend/gpu.py) and [transformed-input implementation](h1_revision_gpu.py) | SSCD and pooled-RGB features, candidate search, blend fitting and query transformations |
| [Figure example](examples/) | The two source images and the 50:50 blend shown in Figure 1 |

We store score archives as gzip-compressed JSON Lines, with one case and its query records per line. We store assignments as compressed JSON, with source IDs and gallery membership. We retain the recorded scores and use dataset-relative image paths in the exported assignments. We record SHA-256 digests for the data and figures in [SHA256SUMS](SHA256SUMS). The repository includes the three illustrated images. The full generated pixel corpus and model checkpoints are required for a new scoring run. We used a frozen SSCD-Large descriptor with FP32 inference, disabled TF32 for scoring and ran on an RTX 5080.

## 5. Recompute results from recorded scores

We use Python with NumPy, SciPy and Pillow for the statistical replay. The saved scores allow this replay on CPU.

```bash
python -m pip install -r requirements.txt
python replay_results.py
python replay_rgb_calibration.py --check
```

We recompute and check the original H1–H3 results, the revised RGB, JPEG and crop summaries and the known-crop control against the archived outputs. We report our results for the specified generator checkpoints, gallery, distractor pool, blend family and transformation settings.

We also check [RGB calibration sensitivity](data/revised/rgb-calibration-sensitivity.json) on the same test cases. With the locked thresholds the B2−B1 interaction was +40.62 percentage points. Using the stored RGB scores from a separate set of 400 calibration negatives reduced it to +1.64 points (95% interval [−0.81, 4.08]). We give separate false-attribution bounds for the four-type negative mixture and for blends with exactly one registered source.

## 6. Reproduce the calibration, gallery-order, and CUDA checks

We preserved the exact repository snapshot cited in the manuscript. [GitHub release `ijmir-875eb9b`](https://github.com/Michael-John-73/dsfai/releases/tag/ijmir-875eb9b) · [Zenodo DOI 10.5281/zenodo.24687819](https://doi.org/10.5281/zenodo.24687819)

We provide the [reproducibility archive](reproducibility/verification-replay.zip) with the ranked RGB thresholds, all 160 single-case omissions, paired gallery-order decisions, and the records and totals from the seven CUDA replay stages. For the illustrated street-sweeper and glacier case, we include both original PNGs, the fixed distractor features, and the pixel-scoring commands. We document the generation recipes and checkpoint identifiers for rebuilding the remaining inputs.

We verify the archive after extracting it. Run the following command from the extracted directory. The included README gives the CPU and CUDA commands for the illustrated case and specifies the frozen checkout used for the archived scores.

```bash
python verify_support.py
```

We observed zero decision mismatches in 314,152 locked-threshold comparisons and 79,412 alternative RGB comparisons. These counts include repeated evaluations of the same source cases.
