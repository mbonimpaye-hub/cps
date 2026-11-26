# Why this diagnostic was specified

The completed100-trajectory exploratory ablation found: unfiltered adaptation fitted/deployed20/20 candidates; admission-only14/14; promotion-only20/4; combined14/0. Across12 controlled shifts, utility passes were9,0,1,0 respectively; utility plus retention on assessable controls passed2,0,1,0. The combined arm had6 insufficient-data conditions,10 threshold-bound rejections and4 reference rejections. None reached shadow evaluation.

For the six-channel positive25% shift, the admitted-data threshold was0.9828013621794606 versus initial2.577538129131288. For positive25% FIT301 poisoning it was0.9808520434504255. These are observations motivating a calibration-selection hypothesis, not proof that calibration alone caused model degradation. The old split was made after filtering; the new diagnostic fixes the split first and therefore intentionally changes admitted fitting membership. Within each new fitting condition, the two calibration variants have exactly identical weights, allowing a narrowly attributable threshold comparison.

All numbers above concern synthetic development conditions, not natural benign drift, physical attack feasibility, or independent trials. The earlier completed results remain unchanged and must not be replaced by more favorable diagnostic cells.

Source table hashes:
- summary.csv: 8588c7f459adbbe22ea7d9e26640b61346524eb5798c41eccfe25199d78fbfd4
- utility.csv: 5a4a117b6d528e5252440762dbef9860e6d087da1887901efb6a4864d9998bc4
- poisoning_effects.csv: 3053decdb548d0256f1433d1589f3fcffcf9384a36e4915c6ed7ed55996a5ef5
