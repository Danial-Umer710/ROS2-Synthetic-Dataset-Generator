# Final version against the published fg-keep 0.5 models, 10 training seeds

Final version = new look + ControlNet, strength 0.45, fg-keep 0.5, glass slide kept.
All values are percent. SD = sample standard deviation. Differences are in points, final minus published, paired by training seed.
The published scores are the saved ones; the old models were not run again. All 10 seeds are reported.
The rules were fixed before the test: the main result is real_v2 test, all classes mAP50-95, mean of 10 seeds. Seed 42 is the model to publish, whatever its score is.

## MAIN RESULT: real_v2 test (500 photos, sessions 0007 and 0009), all classes mAP50-95

| Training seed | Published fg-keep 0.5 | Final version | Difference |
|---|---:|---:|---:|
| 0 | 50.44 | 75.32 | +24.88 |
| 1 | 53.44 | 74.74 | +21.30 |
| 2 | 55.79 | 76.40 | +20.62 |
| 3 | 52.88 | 75.77 | +22.89 |
| 4 | 53.31 | 76.08 | +22.77 |
| 5 | 56.43 | 73.99 | +17.56 |
| 6 | 51.81 | 76.36 | +24.55 |
| 7 | 54.13 | 75.68 | +21.55 |
| 8 | 55.99 | 75.23 | +19.24 |
| 42 (model to publish) | 60.70 | 74.28 | +13.59 |
| **Mean of 10 seeds** | **54.49** | **75.39** | **+20.90** |
| SD | 2.89 | 0.84 | 3.41 |

- Wins: 10 of 10
- Paired t-test (two-sided): t(9) = 19.37, p = 1.2e-08
- Wilcoxon signed-rank (exact, two-sided): W = 0, p = 0.0020

| Score | Published | Final version | Difference | Wins | t-test p | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| All classes mAP50-95 | 54.49 ± 2.89 | 75.39 ± 0.84 | +20.90 ± 3.41 | 10/10 | 1.2e-08 | 0.0020 |
| All classes mAP50 | 69.57 ± 3.49 | 94.38 ± 0.85 | +24.82 ± 4.01 | 10/10 | 1.1e-08 | 0.0020 |
| Tube_Holder mAP50-95 | 84.32 ± 1.40 | 83.67 ± 0.93 | -0.65 ± 1.74 | 3/10 | 0.2707 | 0.3223 |
| Tube_Holder mAP50 | 96.77 ± 1.37 | 98.98 ± 0.26 | +2.21 ± 1.39 | 10/10 | 0.0007 | 0.0020 |
| Glass_Tube mAP50-95 | 23.70 ± 4.64 | 59.52 ± 0.73 | +35.81 ± 5.12 | 10/10 | 3.8e-09 | 0.0020 |
| Glass_Tube mAP50 | 39.93 ± 6.54 | 90.16 ± 0.95 | +50.23 ± 6.92 | 10/10 | 2.7e-09 | 0.0020 |
| Slide_Holder mAP50-95 | 53.95 ± 4.29 | 85.35 ± 1.12 | +31.40 ± 4.55 | 10/10 | 4.2e-09 | 0.0020 |
| Slide_Holder mAP50 | 67.76 ± 5.07 | 98.46 ± 0.32 | +30.70 ± 5.14 | 10/10 | 1.5e-08 | 0.0020 |
| Eppendorf_Rack mAP50-95 | 55.99 ± 4.69 | 73.01 ± 2.20 | +17.02 ± 6.08 | 10/10 | 9.8e-06 | 0.0020 |
| Eppendorf_Rack mAP50 | 73.81 ± 5.26 | 89.93 ± 3.05 | +16.12 ± 7.02 | 10/10 | 4.7e-05 | 0.0020 |

## Second result only: real_test (282 photos)

**This is not an independent test.** 139 of the 282 photos are from sessions 0001, 0003, 0004, 0005 and 0006, and these same photos
were used to design and choose the new look. This can make the final version look better here than it is.
Another 50 photos are also in real_v2 test, so the two results share photos. The other 93 are from sessions 0000, 0002 and 0008.

| Training seed | Published fg-keep 0.5 | Final version | Difference |
|---|---:|---:|---:|
| 0 | 48.68 | 68.45 | +19.77 |
| 1 | 50.91 | 67.72 | +16.81 |
| 2 | 53.81 | 69.00 | +15.18 |
| 3 | 49.95 | 69.03 | +19.08 |
| 4 | 50.74 | 68.33 | +17.58 |
| 5 | 53.66 | 67.29 | +13.63 |
| 6 | 51.14 | 69.10 | +17.96 |
| 7 | 52.61 | 68.23 | +15.62 |
| 8 | 52.08 | 68.45 | +16.38 |
| 42 (model to publish) | 56.56 | 67.70 | +11.14 |
| **Mean of 10 seeds** | **52.01** | **68.33** | **+16.32** |
| SD | 2.26 | 0.61 | 2.58 |

- Wins: 10 of 10
- Paired t-test (two-sided): t(9) = 20.01, p = 9.0e-09
- Wilcoxon signed-rank (exact, two-sided): W = 0, p = 0.0020

| Score | Published | Final version | Difference | Wins | t-test p | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| All classes mAP50-95 | 52.01 ± 2.26 | 68.33 ± 0.61 | +16.32 ± 2.58 | 10/10 | 9.0e-09 | 0.0020 |
| All classes mAP50 | 68.40 ± 2.95 | 88.98 ± 0.59 | +20.57 ± 3.18 | 10/10 | 7.4e-09 | 0.0020 |
| Tube_Holder mAP50-95 | 79.27 ± 1.40 | 79.53 ± 0.70 | +0.26 ± 1.85 | 4/10 | 0.6694 | 0.8457 |
| Tube_Holder mAP50 | 94.83 ± 1.61 | 96.72 ± 0.55 | +1.89 ± 1.70 | 9/10 | 0.0065 | 0.0195 |
| Glass_Tube mAP50-95 | 27.52 ± 4.51 | 54.00 ± 0.60 | +26.49 ± 4.62 | 10/10 | 2.2e-08 | 0.0020 |
| Glass_Tube mAP50 | 42.20 ± 6.38 | 77.72 ± 0.79 | +35.52 ± 6.20 | 10/10 | 2.2e-08 | 0.0020 |
| Slide_Holder mAP50-95 | 43.08 ± 3.87 | 71.92 ± 0.84 | +28.83 ± 4.01 | 10/10 | 2.9e-09 | 0.0020 |
| Slide_Holder mAP50 | 61.98 ± 5.40 | 94.36 ± 0.61 | +32.38 ± 5.66 | 10/10 | 2.2e-08 | 0.0020 |
| Eppendorf_Rack mAP50-95 | 58.18 ± 1.98 | 67.87 ± 2.05 | +9.69 ± 3.11 | 10/10 | 4.1e-06 | 0.0020 |
| Eppendorf_Rack mAP50 | 74.61 ± 2.59 | 87.11 ± 2.04 | +12.50 ± 3.12 | 10/10 | 4.9e-07 | 0.0020 |

## How to read this

- The difference is the effect of the whole final version (new look and new shapes, new images, slide kept), not of ControlNet alone.
- The 10 seeds change only the training. There is one rendered dataset for each version, so other scenes could give another difference.
- The photos come from only two sessions in the main test. The tests do not show how other rooms or cameras would score.
- Only the first row of the real_v2 table is the main result. The class rows are extra information, without correction for many tests.
- The published models were trained on Windows, the new ones in Docker, with the same settings and package versions.
