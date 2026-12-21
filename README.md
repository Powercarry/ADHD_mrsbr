# Predicting reward sensitivity from resting-state functional connectivity

MATLAB code for model development in Dataset 1 (71 children) and independent validation in Dataset 2 (61 children). The analysis starts with Fisher-z-transformed functional connectivity (FC). Participant data and fitted models are not included.

## Run

The study used MATLAB R2024b with Statistics and Machine Learning Toolbox. The elastic net loop uses `parfor`. For serial execution, replace `parfor` with `for`.

Open the folder containing the five functions in MATLAB. Put the input files in a new `data` subfolder. Use a fresh copy because rerunning the code replaces previous outputs with the same names.

```matlab
dataDir = fullfile(pwd, 'data');
M1_cov(dataDir);
pooled(dataDir);
T = select_models(dataDir);
freeze_models_cov5(T, [], dataDir);
[predictions, metrics, nullR] = run_external_validation(dataDir);
writetable(metrics, fullfile(dataDir, 'validation_metrics.csv'));
```

## Inputs

Use the same participant order within each dataset and the same node order, covariate order, coding and units across datasets. Provide complete numeric values.

| File | Required contents |
| --- | --- |
| `rest_1_mats.mat` | `rest_1_mats`, a 268 × 268 × 71 array of Dataset 1 FC matrices |
| `propertise.mat` | `propertise`, a 71 × 3 matrix of observed scores in the order Fun-Seeking, Reward Responsivity, Drive |
| `control.mat` | `control`, a 71 × 5 matrix of Dataset 1 covariates |
| `external.mat` | `X` (61 × 35,778 FC features), `C` (61 × 5 covariates) and `ID` (61 unique pseudonymous row identifiers) |
| `scores.csv` | Dataset 2 columns `ID,Fun_Seeking,Reward_Responsivity,Drive` in the same row order as `external.mat` |

Use five columns in both `control` and `C`. The recommended order is age in years, sex, mean framewise displacement in mm, proportion of censored volumes (0–1), and medication history (0 = medication-naive, 1 = previously medicated). Use consistent numeric sex coding. The functions add an intercept.

To construct `X` from a 268 × 268 × 61 array named `FC2`, use MATLAB's column-wise upper triangle without the diagonal.

```matlab
ids = find(triu(true(268), 1));
V = reshape(FC2, [], size(FC2, 3));
X = double(V(ids, :).');
```

## Analysis and outputs

1. `M1_cov.m` screens edges by partial correlation in each leave-one-out training set. Ten-fold cross-validation selects the elastic net penalty within each training set. Fold predictions and selection frequencies are stored in `ENR_results/M1_cov/<target>/`.
2. `pooled.m` fits traditional CPM, ridge regression and a covariate-only baseline on the same leave-one-out splits. It saves one MAT file per target.
3. `select_models.m` selects the screening threshold and model settings using pooled Dataset 1 prediction correlations. These correlations describe model selection. `train_grid.csv` lists the selected settings and `selected.mat` contains the corresponding out-of-fold predictions.
4. `freeze_models_cov5.m` repeats screening on all of Dataset 1, reselects the elastic net penalty by ten-fold cross-validation and saves `locked.mat`. For each target, columns of `W` and `H` follow the order elastic net, traditional CPM, ridge. `H` contains the intercept followed by five unpenalized coefficients. `baseline` holds the three covariate-only fits. The final elastic net penalties are stored in `lambda([1 4 7])`.
5. `run_external_validation.m` applies the fixed models to Dataset 2. `metrics` reports Pearson's r, its Fisher 95% interval, two-sided permutation p, predictive R² relative to the validation mean, RMSE and MAE. Each column of `nullR` corresponds to one row of `metrics`. Keep individual predictions and local data files private.

The final Fun-Seeking elastic net weights are in `W(:,1)`. The sign of each nonzero weight gives its coefficient direction. `stableMask(:,1)` marks final edges with nonzero coefficients in more than 90% of folds (at least 64 of 71). Validation uses the full fitted model.

## Permutations

The validation function uses the same 10,000 permutations of observed scores for every model and target. If available, `data/permutation_indices_2026.mat` supplies `indices` (10,000 × 61, one permutation of 1 through 61 per row). Optional `ids` specify the reference row order. Without `ids`, the order must match `external.mat`. Without the file, MATLAB generates the permutations using seed 2026. Use the original indices and row order for exact replication of permutation p values.
