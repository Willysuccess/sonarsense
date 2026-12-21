# Synthetic sonar robustness validation

The current classifier was tested against controlled perturbations of the supplied 208 labeled sonar rows. Each condition contains five deterministic replicates, so the results show how sensitive the fitted pipeline is to measurement corruption. They do not measure performance on new sonar targets or a new collection environment.

The clean reference scored 100% because the model was evaluated on the same rows used to fit the final pipeline. That result is an in-sample reference only. Small Gaussian noise with a standard deviation of 0.005 also left the predictions unchanged.

At a noise standard deviation of 0.02, mean accuracy was 86.7%. Mine recall stayed at 99.6%, but the false-rock rate rose to 28.0%. In this report, false-rock rate means the share of real rock rows that were classified as mines. The model became more likely to raise mine alerts under this disturbance.

At a noise standard deviation of 0.05, mean accuracy fell to 56.2%. Mine recall remained 99.8%, while the false-rock rate rose to 93.8%. This is a strong distribution shift: the model detects nearly every mine in the perturbed set, but it labels most rocks as mines.

When 10% of feature values were replaced with zero, mean accuracy was 95.9%. Mine recall was 93.7%, and the false-mine rate was 6.3%. This suggests that isolated missing measurements are less damaging than broad additive noise for this model.

The combined condition, with noise standard deviation 0.02 and 10% feature dropout, produced 81.6% mean accuracy. Mine recall was 96.2%, and the false-rock rate was 35.1%. The combined corruption is materially harder than either mild corruption alone.

## Files

`synthetic_robustness_dataset.csv` contains all 6,240 generated rows. Each row retains its source row, condition, replicate, and inherited label. The individual condition files contain one representative replicate for easier inspection. `synthetic_validation_results.csv` contains the metrics for every replicate. `synthetic_validation_summary.csv` and `.json` contain the grouped means and standard deviations.

## How the data was generated

For noise conditions, independent Gaussian noise was added to every feature and values were clipped to the original 0–1 range. For dropout conditions, selected feature values were replaced with zero. The labels were inherited from the source rows. The generator uses fixed seeds so the files can be recreated exactly.

## Interpretation

This test identifies sensitivity to measurement degradation. It does not replace external validation. The next real validation set should contain newly collected labeled scans from the intended sensor and operating conditions. The threshold should then be selected against the cost of false mine alerts and missed mines.
