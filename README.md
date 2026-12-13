# Return30 | Synthetic inpatient returns
A learning project for health data science. No real patients, no clinical use. The analysis unit is an eligible discharge, so the same person may contribute multiple times.

## Scope and AI contribution
This portfolio project uses only Synthea-generated data. It contains no NHS or other real patient records. I chose the readmission question, specified the pipeline and requested a comparison of calibration and survival methods. An AI coding assistant wrote and ran the FHIR extraction, PostgreSQL cohort queries, model training, temporal evaluation, patient-level bootstrap and tests. It also generated the FastAPI example, Dockerfile, dashboard and documentation. The Docker image has not been built or tested. The results describe simulator behaviour and have no clinical application.

## Results
Of 2,812 eligible discharges, 419 had a return within 30 days. Only nine met the ED-linked proxy, so the prediction target covers all inpatient returns. Among 825 later discharges, gradient boosting achieved ROC-AUC 0.879 but predicted 11.2% risk on average against 15.0% observed. Recalibration did not consistently reduce Brier loss across 2,000 paired patient-level bootstrap draws.

See [evaluation notes](FINDINGS.md), [SQL](cohort.sql) and [full results](comparison.csv). Run `python evaluate.py` for the extended comparison.

## Start with the evidence
Open report.html locally. Switch to **New patients only** to test whether results depend on seeing the same people before 2022. Inspect metrics.json for unrounded scores and calibration bins. The bundled cohort.csv contains only synthetic IDs, engineered features and labels. No binary model is distributed. Regenerate the model locally from the included cohort before running the API.

## Run from this directory
Tested on Linux x86-64 with Python 3.12 and PostgreSQL 16.2 in stand-alone mode. Use a non-root user. No database service or password is needed. On Apple Silicon use a compatible Linux VM if pgserver has no wheel.
    
    python3.12 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    export OMP_NUM_THREADS=2
    python train.py
    pip install pgserver==0.1.4
    python -m unittest -v
    uvicorn api:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs and POST to /score. Example input:

    {"age_years":72,"stay_days":4.0,"prior_ip":1,"prior_ed":2,"hypertension":true,"diabetes":false,"heart_failure":false}

The API returns a demonstration score from the prespecified logistic model, not an emergency admission probability. The version fingerprints the input cohort and analysis code. Only load a locally trained joblib file. No authentication or live monitoring is provided. Keep the demo local. The Dockerfile is supplied but its build has not been tested. After training:

    docker build -t return30 .
    docker run --rm -p 127.0.0.1:8000:8000 return30

## Recreate the upstream pipeline
Use Java 21 and the official [Synthea release](https://github.com/synthetichealth/synthea/releases). The rolling release may change. The original JAR SHA-256 was 1f3db1eba5fc4bb0808e1eab7a863801ddf77887ab71705f142ea9092390c15f. The simulator and raw bundles are not bundled. A different build may produce different data. Use a fresh project copy to preserve the reference results.

    sh generate.sh /path/to/synthea-with-dependencies.jar 3500
    python build.py
    python train.py
    python -m unittest -v

The generator requests ages 55–90 at the reference date, allows historical deaths and exports ten years of history per record. Only adult inpatient spells enter the cohort. build.py projects Patient, Encounter and Condition from Synthea FHIR R4 bundles into temporary Postgres tables. Duplicate resource IDs and broken patient references fail the build. Missing or reversed periods are counted and excluded. Missing diagnosis recording times are excluded. See qc.json for observed counts. No real hospital interoperability or full FHIR conformance is claimed.

## Audit the definition
1. Overlapping and touching IMP intervals become a continuous stay. A running maximum rather than just LAG(end) handles a short stay nested in a longer one.
2. At each eligible discharge, any subsequent admission in (0,30 days] counts, including planned care. A secondary ED proxy requires an EMER encounter starting after discharge and no more than 24 hours before a qualifying admission. This timing cannot establish emergency admission status. Standalone ED visits never count. The proxy was too sparse to model.
3. Index discharges start in 2016 with 30 days of administrative follow-up through 1 January 2025. Excluding deaths within the horizon conditions on survival and may bias estimates. A real study would need competing-risk and incomplete follow-up handling. A one-year lookback is assumed observable. Prior counts use episode starts before admission. SNOMED CT history flags use exact codes 59621000, 44054006 and 88805009 known by discharge. No code hierarchy expansion. Missing codes do not establish absence of disease.
4. Freeze training labels before 2022, exclude the immature 30-day boundary window and evaluate later discharges. The unseen subset excludes patients with eligible training rows. No test-based tuning. Compare average precision to test prevalence, Brier score to the constant training-rate baseline, and mean predictions to observed rates. Calibration bins have different boundaries per model. The drift table is a retrospective mean-shift check. No clinical or deployment inference is justified.

## Why is the AUC high?
Run `python audit.py` for the [sensitivity analysis](audit.csv) and [permutation results](importance.csv). These checks are exploratory and reuse the same test period. The AI assistant also implemented and ran these checks and the model export.

* A score consisting only of the number of prior inpatient spells in the 365 days before admission reached AUROC 0.8753, versus 0.8789 for boosting. The paired difference was 0.0036 (95% patient bootstrap interval −0.0254 to 0.0373, 2,000 draws). Refitting without that count reduced AUROC to 0.6506. Shuffling this feature across test discharges gave the largest mean drop. This identifies reliance on prior utilisation, not a causal mechanism.
* Average precision was 0.6385 versus 0.6188 for the count alone, with prevalence 0.1503. The seven-feature logistic model scored AUROC 0.8618 and AP 0.5971.
* The test set included 207 people with training discharges and 314 without. Among those 314, AUROC was 0.894 across 475 discharges. Earlier encounters remain available for history features. Just 27 people accounted for all 124 positive discharges. Using only the first test discharge per person changes the population and leaves 18 positives out of 521, with AUROC 0.6764. The headline result is discharge-weighted.
* Scoring assumes discharge time. Prior counts exclude the index admission. Conditions use recording and onset times where available. Length of stay is available only at discharge. Future return time, patient ID and outcomes are excluded from predictors. Eligibility still depends on surviving 30 days. This introduces retrospective selection and limits prospective use. Synthetic event schedules may explain repeated returns. No inference about real hospitals follows.

## Trained gradient boosting model
[boosting.json](boosting.json) contains the fitted trees, feature order, intercept and cohort checksum. Run `python predict.py` with standard Python for a synthetic example. The model expects complete numeric features in the units specified above, with binary diagnoses encoded as zero or one. Run `python export_model.py` after installing the pinned requirements to retrain and check predictions against scikit-learn on all 2,812 records (absolute tolerance 1e-12). The separate FastAPI demo still uses logistic regression. The JSON export has SHA-256 `f44819133ecf720d201d902abe86bb701d4320353e132c7062d27f00b4899b24`.
