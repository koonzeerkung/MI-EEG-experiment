TangentSpace - MODEL FOLDER (classic baseline)
==========================================================================

References
  Barachant A, Bonnet S, Congedo M, Jutten C. Multiclass Brain-Computer
  Interface Classification by Riemannian Geometry. IEEE Trans Biomed Eng
  2012;59(4):920-928. doi:10.1109/TBME.2011.2172210
  He H, Wu D. Transfer Learning for Brain-Computer Interfaces: A Euclidean
  Space Data Alignment Approach. IEEE Trans Biomed Eng 2020;67(2):399-410.
  Fang H, Jin J, Daly I, Wang X. Feature Extraction Method Based on Filter
  Banks and Riemannian Tangent Space in Motor-Imagery BCI. IEEE J Biomed
  Health Inform 2022;26(6):2504-2514. doi:10.1109/JBHI.2022.3146274
  (filter bank + tangent space per band)

Model (model.py, scikit-learn + pyriemann, KIND "sklearn")
  spatial covariance per trial (OAS shrinkage) -> tangent space at the
  Riemannian mean (C(C+1)/2 = 55 features for 10 channels) -> logistic
  regression. No epochs: one fit per fold (validation F1 is reported, then
  the model is refit on all training subjects).
  Hyperparameters (SETTINGS "model"): estimator "oas", metric "riemann",
  C 1.0, max_iter 2000, n_bands (None = from the data)
  Filter-bank input (data.filter_bank, also with data.csp_filters): one
  covariance and tangent space per band, vectors concatenated (6 x 55 = 330
  features for the raw filter bank, 6 x 10 = 60 for 4 CSP channels per band).
  Cross-band covariances are left out (near zero for separate bands, they
  would only add noise). With one band the model is unchanged (checked: the
  same predictions as before, 0 of 4723 differ).

Run (from the project root; or set "architecture": "TangentSpace" in main.py)
  conda run -n eeg python main.py --arch TangentSpace
  conda run -n eeg python main.py --arch TangentSpace --task lrfr --experiment cv+final
  About 20 s for 5 folds (CPU).

Results
  Produced by the experiment runs, not stored here in advance: every run writes
  results/<name>/summary.txt, and python main.py --report (project root)
  collects all runs into report/.
