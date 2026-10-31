
# 🧠 EEG-Based Schizophrenia Detection

Detecting schizophrenia from EEG recordings using **Phase Locking Value (PLV) brain-connectivity graphs**, **graph-theoretic features**, and a custom **Adaptive Multi-Kernel Extreme Learning Machine (AMKELM)** written from scratch in NumPy.

**🔗 Live demo:** https://2lw9mhudb3ahvq3qtfu5yh.streamlit.app/

> ⚠️ **Research prototype only.** This is not a medical device and must not be used for clinical diagnosis.

---

## Overview

Schizophrenia is associated with altered functional connectivity between brain regions. This project models each EEG recording as a network: electrodes are nodes, and the phase synchronization between them (PLV) defines the edges. Topology features of these graphs are then used to classify subjects as **schizophrenic** or **healthy**.

## Pipeline

| Step | What happens |
|------|--------------|
| 1. Load EEG | Reads `.eea` (MSU dataset) and `.edf` (RepOD dataset) files |
| 2. Segment | 5-second windows with 50% overlap |
| 3. Band filtering | Butterworth band-pass into delta, theta, alpha, beta, gamma |
| 4. PLV graphs | Hilbert-transform phase → channel × channel PLV matrix → thresholded at the median to get an adjacency matrix |
| 5. Graph features | Degree, clustering coefficient, betweenness centrality, local efficiency, global efficiency, characteristic path length, density, mean PLV |
| 6. Feature selection | CSO (bi-objective) selects the most informative features |
| 7. Classification | AMKELM, then majority vote across epochs gives the subject-level prediction |

## AMKELM

A kernel Extreme Learning Machine that combines three kernels with learned weights:

```
K = w₁·K_rbf + w₂·K_poly + w₃·K_linear
```

The weights come from a Fisher-criterion score for each kernel, and the output weights are solved analytically. No sklearn classifier is used; the model is implemented in pure NumPy.

## Datasets

| Dataset | Subjects | Channels | Sampling rate | Format |
|---------|----------|----------|---------------|--------|
| MSU | 84 | 16 | 128 Hz | `.eea` |
| RepOD | 28 | 19 | 250 Hz | `.edf` |

The app picks the right model automatically from the uploaded file extension.

> 📎 Add dataset links / citations here: `[MSU dataset link]`, `[RepOD dataset link]`

## Results

Evaluated with 10-fold stratified cross-validation.

| Dataset | Accuracy | Sensitivity | Specificity | AUC |
|---------|----------|-------------|-------------|-----|
| MSU | `XX.XX%` | `XX.XX%` | `XX.XX%` | `X.XXX` |
| RepOD | `XX.XX%` | `XX.XX%` | `XX.XX%` | `X.XXX` |

> 📎 Fill these in from `outputs/amkelm_results.json`, and add your ROC plot: `![ROC curves](outputs/roc_comparison.png)`

## Demo app

The Streamlit app has five pages:

- **Home**: pipeline overview and model status
- **Predict New Patient**: upload an EEG file and get a prediction with confidence, a per-epoch timeline, frequency-band contribution, and kernel weights
- **Results & Metrics**: upload the results JSON to compare classifiers
- **PLV Graph Viewer**: visualize PLV and adjacency matrices for all 5 bands
- **About**

## Run locally

```bash
git clone https://github.com/mathsandcodes-hash/EEG-Detection-of-Schizophena-.git
cd EEG-Detection-of-Schizophena-
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure

```
├── app.py                   # Streamlit app + full inference pipeline
├── project2_complete.ipynb  # Training, feature selection, evaluation
├── requirements.txt
├── model/                   # Trained models (amkelm_msu.pkl, amkelm_repod.pkl)
├── outputs/                 # Metrics, plots
└── predictions/             # Sample predictions
```

## Tech stack

Python · NumPy · SciPy · scikit-learn · pandas · Matplotlib · Streamlit

## Limitations

- Small datasets (84 and 28 subjects), so results may not generalize to other recordings or clinical settings.
- Models are trained per dataset because channel counts and sampling rates differ.
- Research prototype; not validated for clinical use.

## Reference

Inspired by Aich et al., 2025, *Scientific Reports*. This project replaces CWT scalogram images with PLV graphs, CNN features with graph-topology features, and the original classifier with AMKELM.

## Author

**Soumya Pratim Ghosh**, B.Tech CSE, KIIT
📧 ghoshsoumyapratim@gmail.com · [LinkedIn](https://www.linkedin.com/in/soumyapratim-ghosh)
