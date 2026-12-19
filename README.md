# COSC 31000 — Wheat Seed Classification

## Project objective

Classify three wheat varieties (Kama, Rosa, Canadian) using seven numerical kernel measurements with a TensorFlow/Keras neural network.

## Dataset

UCI Seeds dataset, 210 samples, 70 per class. Source: Charytanowicz et al. (2010), *Seeds*, UCI Machine Learning Repository, DOI: 10.24432/C5H30K. CC BY 4.0.
Original source: https://archive.ics.uci.edu/dataset/236/seeds
Assignment-listed Kaggle dataset: https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci (equivalence to the UCI copy has not been independently verified).

## Method

- Stratified 70/15/15 train, validation and test split.
- StandardScaler fitted on the training split only.
- Two feedforward neural networks trained with Adam and sparse categorical cross-entropy.
- The two architectures were compared using validation loss before held-out test evaluation.
- MLflow tracks parameters, training curves, validation metrics, models and selected-model test metrics.

## Results

- Selected architecture: alternative_32_16
- Validation accuracy: 90.32%
- Held-out test accuracy: 81.25% (26/32 correct)
- Test macro F1: 0.8089

The selected model had the lower validation loss in the recorded comparison. See the executed notebook, `artifacts/model_comparison.csv`, `artifacts/test_report.json` and `artifacts/confusion_matrix.png` for details.

## Run locally

Use a Python version supported by TensorFlow (training used Python 3.13.7).
Install dependencies with `python -m pip install -r requirements.txt`.
Launch with `python -m streamlit run app.py`.

To reproduce training, install dependencies with `python -m pip install -r requirements-training.txt` and open `COSC31000_Final_Project.ipynb` from the repository root (the directory containing `app.py` and `data/`). Run the cells in order. The notebook reuses the checked-in `app.py` and exports a separate `wheat-seeds-project/` inference folder. To reproduce training again, use the notebook in the original repository, not the export folder.
To inspect experiment tracking, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the training notebook directory. The MLflow database is local and is recreated by running the notebook.

## Deployment

The inference interface is built for Streamlit Community Cloud using `app.py` and a compatible Python version. Reported application URL: https://cosc31000-wheat-seeds.streamlit.app/ (live availability not independently verified during this review).

## Limitations

The dataset is small, and the holdout contains only 32 kernels. Results may not generalize to other populations or measurement methods. Softmax outputs are not calibrated confidence estimates. This is an educational classifier, not a laboratory identification tool.

## AI assistance

ChatGPT assisted with project development guidance and documentation review. Course-specific AI-use and disclosure requirements must still be checked.
