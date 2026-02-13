# Project 1 - Embedding for Text Mining and NLP

This project is organized into three main notebooks:

- `part_1.ipynb`: Q1–Q3, Q7-Q11
- `part_2.ipynb`: Q4–Q6, Q12–Q14 
- `part_3.ipynb`: Q15-Q18 

Refer to `project_spec.md` for the full question list and requirements.

## Requirements

- Python 3.9+ (3.10+ recommended)
- Jupyter Notebook or JupyterLab

Common dependencies used across the notebooks:

- numpy, pandas, scipy
- scikit-learn, nltk
- matplotlib, seaborn
- umap-learn
- sentence-transformers, transformers, datasets
- torch, tqdm

To install a minimal set:

```
python -m pip install -U jupyter numpy pandas scipy scikit-learn nltk \
  matplotlib seaborn umap-learn sentence-transformers transformers datasets torch tqdm
```

## Data and Assets

Place the following files in this folder:

- `Project1-ClassificationDataset.csv` (main dataset)
- `glove.6B.300d.txt` (GLoVE embeddings)

If you need the GLoVE file, download `glove.6B.zip` from
https://nlp.stanford.edu/projects/glove/ and extract `glove.6B.300d.txt` here.

## Run Locally

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies (see Requirements).
3. Launch Jupyter and open the notebooks:

```
cd /Users/aryamankumar/Desktop/ECE_219/Project1
jupyter lab
```

4. Run the notebooks in order:
   - `part_1.ipynb`
   - `part_2.ipynb`
   - `part_3.ipynb`

### Path Configuration

If you see hard-coded paths (for example in `part_3.ipynb`), update them to
your local directory. 

## Run on Google Colab (Optional)

1. Upload `part_1.ipynb`, `part_2.ipynb`, `part_3.ipynb`,
   `Project1-ClassificationDataset.csv`, and `glove.6B.300d.txt`.
2. Install any missing packages in the first cell, for example:

```
!pip install -q umap-learn sentence-transformers transformers datasets
```

3. Run the notebooks in order.

## Outputs

Notebook outputs include plots, evaluation metrics, and any optional model
artifacts or result folders (e.g., `q17_cross_encoder_*`) created by the
notebooks.
