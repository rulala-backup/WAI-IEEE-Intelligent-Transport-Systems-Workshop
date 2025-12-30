# LLaMA + RAG in ITS and GAN/WGAN for Imbalanced Predictive Maintenance (Scania APS)

This repository contains a set of Jupyter notebooks and sample data used to explore two complementary themes in Intelligent Transportation Systems (ITS):

1) **Predictive maintenance / road-safety analytics on the Scania APS Failure dataset**, with a focus on **highly imbalanced classification** and **synthetic minority-class generation using GANs/WGANs**.  
2) **Retrieval-Augmented Generation (RAG)** using **LLaMA via Ollama + LangChain**, including a simple **web-URL-to-RAG** demo.

A slide deck that accompanies this work is included as **`YF_WIE_2025.pdf`** (see “Slides” below).

---

## Repository contents

### Notebooks

- **`1_DataExploration_YF.ipynb`**  
  Data loading + exploratory steps for the **Scania APS Failure** dataset:
  - Reads the original train/test CSVs (skipping the first ~20 description rows).
  - Cleans missing values (the dataset uses `na`), drops all-NaN columns.
  - **Imputes missing values** (mean imputation in the current notebook).
  - Optional normalization and visual checks.
  - Runs **PCA** (default: 3 components) and exports processed CSVs.

  **Outputs written by this notebook** (also included in the provided dataset zip):
  - `imp_aps_mean_failure_training_set.csv`
  - `imp_aps_mean_failure_test_set.csv`
  - `pca_aps_mean_failure_train_set.csv`
  - `pca_aps_mean_failure_test_set.csv`

- **`2_ClsuteringFailure_YF.ipynb`** *(filename kept as-is)*  
  Focuses on **failure-subtype exploration** and feature-driven clustering:
  - Loads Scania APS data and inspects class imbalance.
  - Uses **KMeans** to split the minority class into **two clusters** (failure “types”).
  - Evaluates cluster quality (e.g., **silhouette score**) and performs EDA/visualization.
  - Uses **XGBoost** feature importance to identify discriminative features.

- **`YF_GAN_WGAN_Minority_Class_Notebook.ipynb`**  
  Trains **Vanilla GAN** and **WGAN** (PyTorch) on the **minority class** (class = 1):
  - Loads `pca_aps_mean_failure_train_set.csv`
  - Filters minority samples and trains GAN/WGAN generators
  - Generates synthetic minority samples
  - Combines synthetic minority + real majority and trains a baseline classifier for comparison

- **`Llama_RAG_for_web_url_TS.ipynb`**  
  A compact **RAG demo** (Colab-friendly) using:
  - **Ollama** (to run LLaMA locally/within Colab)
  - **LangChain** (loader, splitter, embeddings, vector store)
  - **ChromaDB** (vector store)
  - **Gradio** (simple UI)

  It demonstrates loading a web page (example URL in the notebook), chunking it, embedding, retrieving context, and answering questions with the LLM.

### Data

- **`ScaniaDataset-20251230T143601Z-1-001.zip`**  
  Contains:
  - Original Scania APS failure train/test CSVs  
  - A short dataset description text file  
  - Preprocessed versions (imputed + PCA outputs)

### Slides

- **`YF_WIE_2025.pdf`**  
  Slide deck: *“Llama in Intelligent Transportation Systems and the role of Generative Adversarial Networks”*

---

## Dataset

The dataset is stored as a ZIP file via **Git LFS** (Large File Storage).

That means:
- If you **clone the repo without Git LFS**, you may end up with a tiny “pointer” file instead of the real ZIP.
- On **Binder**, you may also need to **pull Git LFS files** before unzipping.

### Unzip (recommended)

The ZIP already contains a top-level folder named `ScaniaDataset/`. So the simplest (and usually best) option is:

```bash
unzip ScaniaDataset-20251230T143601Z-1-001.zip
```

After unzipping you should have:

```text
ScaniaDataset/
  aps_failure_training_set.csv
  aps_failure_test_set.csv
  imp_aps_mean_failure_training_set.csv
  imp_aps_mean_failure_test_set.csv
  pca_aps_mean_failure_train_set.csv
  pca_aps_mean_failure_test_set.csv
  aps_failure_description.txt
```

### If you want to unzip into a specific folder

If you prefer a dedicated destination directory, unzip into a **parent** folder (to avoid creating `ScaniaDataset/ScaniaDataset/...`):

```bash
mkdir -p data
unzip ScaniaDataset-20251230T143601Z-1-001.zip -d data
# -> data/ScaniaDataset/...
```

> You might see examples like:
>
> ```bash
> unzip ScaniaDataset-20251230T143601Z-1-001.zip -d ScaniaDataset
> ```
>
> This will usually create a nested directory (`ScaniaDataset/ScaniaDataset/...`) because the ZIP already includes `ScaniaDataset/` inside it.

---

## Using Binder: pulling Git LFS + unzipping the large file

When running on **Binder**, do the following *once per session*.

1) **Open a Terminal** in Binder (New → Terminal).

2) **Check the ZIP size** (this is the fastest way to detect an LFS pointer file):

```bash
ls -lh ScaniaDataset-20251230T143601Z-1-001.zip
```

- If the file size looks “real” (tens/hundreds of MB), continue to **unzip**.
- If it’s suspiciously tiny (often a few KB or less), it’s likely an **LFS pointer** and you must pull the real file first.

3) **Pull LFS files (if needed):**

```bash
git lfs install
git lfs pull
```

If `git lfs` is not found in Binder, you have two options:

- **(Repo-owner / best approach)** add these files to the repo so Binder installs LFS automatically:
  - `apt.txt` containing:
    ```
    git-lfs
    ```
  - `postBuild` containing:
    ```bash
    #!/usr/bin/env bash
    set -e
    git lfs install
    git lfs pull
    ```

- **(Manual / may depend on the Binder image)** try installing it in the session (works on some images):
  ```bash
  sudo apt-get update
  sudo apt-get install -y git-lfs
  git lfs install
  git lfs pull
  ```

4) **Unzip the dataset:**

```bash
unzip ScaniaDataset-20251230T143601Z-1-001.zip
```

5) **Sanity-check extracted files:**

```bash
ls -lh ScaniaDataset | head
```

> If you see errors like “End-of-central-directory signature not found” or “not a zip file”, it usually means the file is still the **Git LFS pointer** (step 3).

---

## Tips for unzipping large ZIP files (general)

If you’re unzipping a large file locally, on Binder, or on a remote server:

- **Check disk space first**:
  ```bash
  df -h
  ```

- **Preview what’s inside without extracting**:
  ```bash
  unzip -l ScaniaDataset-20251230T143601Z-1-001.zip | head
  ```

- **Test ZIP integrity**:
  ```bash
  unzip -t ScaniaDataset-20251230T143601Z-1-001.zip
  ```

- **Extract quietly (less terminal spam)**:
  ```bash
  unzip -q ScaniaDataset-20251230T143601Z-1-001.zip
  ```

- **Extract only specific files** (useful when space is tight):
  ```bash
  unzip ScaniaDataset-20251230T143601Z-1-001.zip "ScaniaDataset/pca_*.csv" -d .
  ```

- **Alternative: unzip with Python** (helpful when `unzip` is missing):
  ```bash
  python - <<'PY'
  import zipfile
  zip_path = 'ScaniaDataset-20251230T143601Z-1-001.zip'
  with zipfile.ZipFile(zip_path, 'r') as z:
      z.extractall('.')
  print('Done extracting')
  PY
  ```

---

## Quickstart

### 1) Unzip the dataset (do this first)

See the **Dataset** section above.

### 2) Install dependencies

#### For Scania / clustering / GAN notebooks (local Python)

```bash
pip install -U pandas numpy matplotlib seaborn scikit-learn scipy xgboost
pip install -U hdbscan psutil
pip install -U torch torchvision
```

Notes:
- `hdbscan` can be the trickiest dependency on some platforms; if you don’t need it, you can skip it.
- If you only want the “classic ML + preprocessing” notebooks, you can skip PyTorch.

#### For the LLaMA + RAG notebook

If you’re running locally (recommended), install **Ollama** first and pull models (example):

```bash
# Install Ollama (follow the official installer for your OS)
ollama pull llama2
ollama pull nomic-embed-text
```

Then install Python packages:

```bash
pip install -U ollama langchain langchain-community chromadb gradio beautifulsoup4
```

If you’re running in **Google Colab**, follow the notebook instructions (it uses `colab-xterm` to install and run Ollama in the runtime).

---

## Do I need to unzip first? And do I need to run notebooks in order?

### Unzip first

Yes — **unzip the dataset before running any notebook that reads Scania CSV files**.

### Run order: “independent” with file dependencies

After unzipping, you can run notebooks **independently** as long as their **input files exist**:

- **`1_DataExploration_YF.ipynb`**
  - **Inputs:** `ScaniaDataset/aps_failure_training_set.csv`, `ScaniaDataset/aps_failure_test_set.csv`
  - **Outputs:** the `imp_*.csv` and `pca_*.csv` files (also included in the ZIP already)

- **`2_ClsuteringFailure_YF.ipynb`**
  - **Inputs:** typically uses the original APS CSVs (and/or preprocessed files depending on your edits)

- **`YF_GAN_WGAN_Minority_Class_Notebook.ipynb`**
  - **Inputs:** `ScaniaDataset/pca_aps_mean_failure_train_set.csv` (already provided in the ZIP)
  - ✅ This means you can run the GAN/WGAN notebook **without** re-running the data exploration notebook, *if you’re happy using the provided PCA output*.

- **`Llama_RAG_for_web_url_TS.ipynb`**
  - **Independent:** does not depend on the Scania dataset ZIP.

A safe workflow is:
1) **Unzip once** → 2) run whichever notebook(s) you need.

---

## If you want to simplify life and NOT use GitHub

You can still use everything here without learning Git:

1. **Download as a ZIP** (from the GitHub page: *Code → Download ZIP*), or ask for the folder as a zip.  
2. **Unzip it** on your machine (or in Google Drive / Colab).  
3. Open the `.ipynb` notebooks in one of these options:
   - **Google Colab:** upload the notebook(s) + the dataset zip, then run.
   - **Jupyter Notebook / JupyterLab:** open locally after `pip install` requirements.
   - **VS Code:** open the folder and run notebooks with the Jupyter extension.

That’s it — no `git clone`, no branches, no commits required.

---

## Notes on the Scania APS dataset

- The APS dataset is **highly imbalanced** (minority class represents failures).  
- Some workflows use a **cost-sensitive** perspective where missing a real failure is much more expensive than a false alarm.

Please review the included dataset description (`aps_failure_description.txt`) and any license terms before redistributing.

---

## Acknowledgements

- Scania APS Failure dataset (IDA 2016 / Industrial Challenge; UCI hosting referenced in the notebook).
- Tutorials and references linked inside the notebooks.

---

## Contact

rula@womeninai.co OR m.jaber@qmul.ac.uk 
