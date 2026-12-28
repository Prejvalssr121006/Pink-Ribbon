# Mammographic Mass

Elter, M. (2007). [Mammographic Mass](https://doi.org/10.24432/C53K6Z) [Dataset]. UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The file `mammographic_masses.data` contains 961 records from the University of Erlangen-Nuremberg, Germany, collected in 2003–2006. [UCI data dictionary](https://archive.ics.uci.edu/dataset/161/mammographic+mass). Retrieved through [a public mirror](https://github.com/adroitashish/Mammographic-mass-dataset/blob/master/mammographic_masses.data.txt), Git blob c94cca9f75f0e7b434dc1468ec4d5c64f585e4aa. Only line endings and filename were normalized. The file has no header.

| Column | Values |
| --- | --- |
| Radiologist assessment | Excluded from training and evaluation |
| Age | Years |
| Mass shape | 1 round, 2 oval, 3 lobular, 4 irregular |
| Mass margin | 1 circumscribed, 2 microlobulated, 3 obscured, 4 ill-defined, 5 spiculated |
| Mass density | 1 high, 2 iso, 3 low, 4 fat-containing |
| Severity | 0 benign, 1 malignant |

Run `python ml/train_report.py` from the project root with Python 3.10 or later. Training drops 130 rows with missing predictors, keeps all 831 complete observations and uses a fixed hash of the four predictors to keep identical profiles in one split. Patient identifiers are unavailable. The model standardizes age on the training set, encodes every category separately and fits L2-regularized logistic regression. The JSON export includes held-out results at a fixed threshold of 0.5, plus rank-based AUC. No radiologist assessment enters the model.

The score demonstrates associations in a historical cohort of already identified masses. The subset selection, missing data and single institution limit generalizability. The score has no external validation or clinical calibration. It cannot measure a person's lifetime risk, assess symptoms or replace a pathology result. Use the mass density recorded for the finding, a different measure from general breast density.
