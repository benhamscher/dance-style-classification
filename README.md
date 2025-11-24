# Dance Style Classification using Laban-Inspired and Frequency-Domain Motion Features

This repository contains the code and scripts associated with the publication:

**"Dance Style Classification using Laban-Inspired and Frequency-Domain Motion Features"**
*Ben Hamscher\*, Arnold Brosch\*, Nicolas Binninger, Maksymilian Jan Dejna and Kira Maag*


## Datasets

This project utilizes three dance motion datasets. Please download and organize them as described below.

### 1. AIST++
*   **Website**: [https://google.github.io/aistplusplus_dataset/](https://google.github.io/aistplusplus_dataset/)
*   **Organization**:
    Download the dataset and organize it into `~/datasets/aist_plusplus_final`. The expected structure includes folders for keypoints and splits (e.g., `keypoints3d`, `keypoints2d`, `5fold_mixed`, etc.).

### 2. Imperial Dance
*   **Repository**: [https://github.com/YunZhongNikki/ImperialDance-Dataset](https://github.com/YunZhongNikki/ImperialDance-Dataset)
*   **Organization**:
    Clone or download the dataset and place the raw data (e.g., `.npy` files) in `~/datasets/ImperialDance`. The processing scripts will generate converted files in `~/datasets/ImperialDanceConverted`.

### 3. Motorica Dance
*   **Repository**: [https://github.com/simonalexanderson/MotoricaDanceDataset](https://github.com/simonalexanderson/MotoricaDanceDataset)
*   **Organization**:
    Download the BVH files and place them in `~/datasets/motorica_dance_dataset/bvh`.

## Installation

Ensure you have Python 3.x installed. Install the required dependencies:

```bash
pip install numpy pandas scikit-learn xgboost matplotlib bvh tqdm
```

## Usage

### AIST++ Evaluation

The main evaluation script for AIST++ is `aistpp_evaluate_models.py`. It uses a configuration file to define the experiments.

To run the evaluation:

```bash
python aistpp_evaluate_models.py --config aistpp_config_full.json
```

*   `aistpp_config_full.json`: Contains settings for dataset paths, folds, models (RandomForest, XGBoost, MLP, etc.), and feature configurations.
*   `aistpp_preprocessing.py`: Contains feature definitions and helper functions. (Note: Ensure this is accessible as `preprocessing` if the script imports it as such).

### Imperial Dance Processing

The `imperial_dance.ipynb` notebook contains the full pipeline for the Imperial Dance dataset:
1.  **Data Loading**: Converts raw `.npy` files to pandas DataFrames (`.pkl`).
2.  **Feature Extraction**: Computes Laban-inspired and frequency-domain features.
3.  **Split Creation**: Generates stratified K-fold splits.
4.  **Model Training**: Trains and evaluates MLP and XGBoost models.

Open and run the notebook in Jupyter or VS Code:
```bash
jupyter notebook imperial_dance.ipynb
```

### Motorica Dance Processing

The `motorica_dance.ipynb` notebook contains the full pipeline for the Motorica Dance dataset. It includes:
1.  **Parsing**: Extracts metadata (style, choreography, etc.) from filenames.
2.  **BVH Processing**: Loads and processes motion data from BVH files.
3.  **Feature Extraction**: Computes Laban-inspired and frequency-domain features.
4.  **Split Creation**: Generates stratified K-fold splits.
5.  **Model Training**: Trains and evaluates MLP and XGBoost models.

Open and run the notebook:
```bash
jupyter notebook motorica_dance.ipynb
```

## Project Structure

*   `aistpp_evaluate_models.py`: Main script for evaluating models on AIST++.
*   `aistpp_config_full.json`: Configuration for AIST++ experiments.
*   `aistpp_preprocessing.py`: Feature extraction and preprocessing utilities.
*   `aistpp_keypoints_only.ipynb`: Notebook for raw keypoint preparation/exploration.
*   `imperial_dance.ipynb`: Complete pipeline for Imperial Dance dataset.
*   `motorica_dance.ipynb`: Processing notebook for Motorica Dance dataset.

## Citation

If you use this code or the ideas presented in our paper, please cite us as follows:

```bibtex
@article{hamscher2025dance,
  title={Dance Style Classification using Laban-Inspired and Frequency-Domain Motion Features},
  author={Hamscher, Ben and Brosch, Arnold and Binninger, Nicolas and Dejna, Maksymilian Jan and Maag, Kira},
  journal={arXiv preprint},
  year={2025}
}
```