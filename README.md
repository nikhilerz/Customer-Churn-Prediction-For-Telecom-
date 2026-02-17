# Telecom Customer Churn Prediction

This project implements a Customer Churn Prediction system using two approaches:
1.  **Decision Tree (ID3 approximated)**: For interpretability and rule extraction.
2.  **Deep Learning (MLP)**: For high-accuracy prediction using Neural Networks.

## Dataset
The project uses the [Telco Customer Churn Dataset](https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv).

## Prerequisites
- Python 3.8+
- TensorFlow
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Installation
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: You can generate requirements using `pip freeze > requirements.txt`)*

## Usage
Run the main script to train both models and see the comparison:
```bash
python main.py
```
Or use the provided batch script if you have path issues:
```bash
run_project.bat
```

## Troubleshooting
- **ModuleNotFoundError: No module named 'tensorflow'**: Ensure you are using a Python version compatible with TensorFlow (e.g., Python 3.9 - 3.12). Python 3.14 is currently not supported.
    - If you have multiple python versions, try `py -3.11 main.py` or specify the full path to a compatible python executable.

## Project Structure
- `data/`: Contains the dataset.
- `src/`: Source code for preprocessing and models.
    - `preprocessing.py`: Data cleaning and transformation.
    - `id3_model.py`: Decision Tree implementation.
    - `dl_model.py`: Deep Learning model implementation.
- `reports/`: Generated graphs and reports.
- `main.py`: Main driver script.

## Results
The trained models will output accuracy, precision, recall, and F1-score. A training history plot for the Deep Learning model will be saved in the `reports/` directory.
