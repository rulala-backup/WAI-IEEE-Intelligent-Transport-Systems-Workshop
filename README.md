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

## Quickstart

### 1) Get the data in the right place

Unzip the dataset:

```bash
unzip ScaniaDataset-*.zip
