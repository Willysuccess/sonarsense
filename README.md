# SonarSense Rock or Mine

A Vercel-ready web application for classifying a sonar scan as **Rock** or **Mine** using the trained RBF Support Vector Classifier pipeline from the supplied dataset.

## What is included

- Polished responsive frontend in `index.html`, `styles.css`, and `app.js`.
- Serverless Python inference endpoint in `api/predict.py`.
- Trained pipeline in `model/sonar_svc_pipeline.joblib`.
- Validation metrics in `model/validation_metrics.json`.
- Optional Streamlit interface in `streamlit_app.py`, using the same model and robustness summary.
- Single-scan and batch CSV workflows.
- Vercel routing and Python runtime configuration.
- Route manifest, dependency file, ignore rules, sample scan, and this deployment guide.
- Synthetic robustness datasets and the reproducible generation script.

## Run locally

Install Python dependencies and start a local static server:

```bash
python3 -m pip install -r requirements.txt
python3 -m http.server 3000
```

The static page needs a serverless-compatible runtime for `/api/predict`. For the closest local Vercel test, install the Vercel CLI and run:

```bash
npm install -g vercel
vercel dev
```

## Deploy from GitHub to Vercel

1. Create a new GitHub repository, for example `sonarsense-rock-mine`.
2. Upload the contents of this folder to the repository root. Do not upload the parent folder around it.
3. In Vercel, select **Add New → Project**, import the GitHub repository, and keep the project root as the repository root.
4. Leave the Framework Preset as **Other**. Vercel will use `vercel.json` and detect the Python function under `api/`.
5. Leave the build command empty and deploy.
6. After deployment, open the site and test one scan or a CSV batch.

No secret environment variables are required for this version. The model is packaged with the project and the API performs input validation before inference.

## Optional Streamlit launch

The same integrated interface can also run on Streamlit:

```bash
python3 -m pip install -r streamlit_requirements.txt
streamlit run streamlit_app.py
```

Vercel deploys the static frontend and `api/predict.py`; it does not run the Streamlit process.

## CSV format

Upload one scan per row with exactly 60 numeric columns. A header row is allowed. The app also accepts a final `R` or `M` label column and ignores that label for prediction.

The file `public/sample_scan.csv` is included as a quick smoke-test input. It is an example from the supplied benchmark data, not independent validation data.

## Synthetic robustness testing

The folder `synthetic_validation/` contains controlled perturbations of the supplied rows. These files test sensitivity to measurement noise and missing feature values. They are not independent external validation. Recreate them with:

```bash
python3 generate_synthetic_validation.py
```

Read `synthetic_validation/SYNTHETIC_VALIDATION_REPORT.md` for the results and limitations.

## Model context

The current model was trained on the supplied 208-row UCI benchmark dataset. Stratified 10-fold validation produced approximately 87.0% accuracy, 88.2% F1, and 95.7% ROC-AUC. These figures are not external validation; public mirrors of the benchmark are copies of the same rows. Obtain new labeled sonar measurements before operational use.
