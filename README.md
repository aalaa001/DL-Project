# Cardiovascular disease detection

This project re-implements the paper's multilayer perceptron on the Framingham `TenYearCHD` dataset and compares it with a one-hidden-layer course baseline of 30 ReLU units.

Paper citation: Auvee, R.B.Z., Fuad, M.F.I., Hossain, Y., Kafi, H.M., Miah, A.S.M., Al Farid, F., Ahmed, S.R., Abdul Karim, H. “Cardiovascular diagnostic detection using multilayer perceptron approach.” *Systems and Soft Computing*, vol. 8, article 200490, 2026. doi:10.1016/j.sasc.2026.200490.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper reported | 0.9450 | 0.9500 | 0.9500 | 0.9500 | 0.9900 |
| Paper MLP | 0.6557 | 0.2540 | 0.6495 | 0.3652 | 0.7058 |
| Course baseline, 30 units | 0.7296 | 0.2414 | 0.3608 | 0.2893 | 0.6782 |

Our models' precision, recall, and F1 are for the positive class. These results are not directly comparable because the dataset differs, about 15% of its records are positive, and each model uses a validation-tuned threshold. The paper MLP threshold was 0.14; the baseline was trained without weight decay and used threshold 0.24.

## Repository layout

```text
.
├── framingham_mlp_v1.ipynb          # training, evaluation, and artifact export
├── framingham.csv                   # input data
├── artifacts/
│   ├── preprocessing.joblib         # shared preprocessing
│   ├── paper/                       # paper MLP weights, threshold, validation probabilities
│   └── baseline/                    # baseline weights, threshold, validation probabilities
├── demo_app/app.py                  # Streamlit demo
├── pipeline.py                      # artifact loading and prediction
└── .streamlit/config.toml            # light theme
```

## Setup

Python 3.12.14 was used. In PowerShell, create a virtual environment, install the pinned packages, and keep `framingham.csv` in the project folder beside the notebook and this README.

```powershell
python --version
python -m venv --system-site-packages "$env:TEMP\framingham-demo"
& "$env:TEMP\framingham-demo\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

## Usage

### Notebook

Run the notebook from the project directory. Its final cell exports model and preprocessing files to `artifacts/`.

```powershell
python -c "import nbformat; from nbclient import NotebookClient; p='framingham_mlp_v1.ipynb'; n=nbformat.read(p, as_version=4); NotebookClient(n, timeout=1800, resources={'metadata': {'path': '.'}}).execute(); nbformat.write(n, p)"
```

### App

Select the Paper MLP or the 30-unit baseline, enter the patient fields, and submit the form. The result shows the model score, the predicted `TenYearCHD` class (`Yes` or `No`), and that model's validation-tuned decision threshold.

Start the demo:

```powershell
python -m streamlit run demo_app/app.py
```

## Data

The paper's original dataset is the [Ulianova cardiovascular disease dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset). This project instead uses the [Framingham Heart Study dataset on Kaggle](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset?utm_source=chatgpt.com). It has 4,240 rows and the target is `TenYearCHD`. The split has 2,968 training rows, 636 validation rows, and 636 test rows.

## Reproducibility

The split is stratified 70/15/15 with random state 42. Python, NumPy, and PyTorch seeds are set to 42. The saved preprocessing file depends on the pinned scikit-learn version in `requirements.txt`.

## Limitations

- The dataset has 644 positive records among 4,240 rows.
- The test split contains 97 positive records.
- The evaluation uses one seed and one split.
- There is no external validation.
