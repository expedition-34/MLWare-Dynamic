# MLWare-Dynamic

A PyTorch-based quad-track malware classification pipeline.

## Overview

This repo contains the core code for:
- processing raw execution trace logs into a quad-track sequence dataset (`process_dataset.py`)
- defining a PyTorch dataset and collate pipeline for multi-track sequences (`dataset_loader.py`)
- constructing a bidirectional LSTM classifier (`lstm.py`)
- training with a stratified oversampling strategy (`train_lstm.py`)
- evaluating the trained model and generating plots (`eval_mat.py`)

## Repository structure

- `dataset_loader.py` - PyTorch `Dataset` implementation and collate function for quad-track input.
- `lstm.py` - Model definition for `QuadTrackLSTM` using separate embeddings for process, level, module, and function tracks.
- `process_dataset.py` - Preprocessing pipeline that reads raw `.json`/`.jsonl` log files, encodes execution context, builds vocabulary mappings, and saves processed dataset artifacts.
- `train_lstm.py` - Training script with a 75/25 malware/benign oversampling strategy, early stopping, and checkpoint saving.
- `eval_mat.py` - Evaluation script that loads a saved model checkpoint, computes classification metrics, and produces ROC/confusion matrix plots.
- `requirements.txt` - Dependency manifest.
- `superfamily/` - JSON mapping files used to map sample SHA IDs to superfamily labels.

## Dataset
The dataset is available at https://zenodo.org/records/11079764

## Processed Dataset
The dataset is available at huggingface
https://huggingface.co/datasets/hikari666/sequential-behavioral-malware-dataset

## Setup

1. Create a Python environment.
2. Install required packages:

```bash
pip install -r requirements.txt
```

3. Prepare raw `.json` or `.jsonl` log files in a source directory.
4. Run preprocessing to build the quad-track dataset:

```bash
python process_dataset.py
```

5. Train the LSTM model:

```bash
python train_lstm.py
```

6. Evaluate the trained model:

```bash
python eval_mat.py
```

## Notes

- `process_dataset.py` expects raw execution trace files in `.json` or `.jsonl` format.
- `train_lstm.py` and `eval_mat.py` expect processed dataset files under `dataset/`, such as `quad_sequence_dataset_final.pkl`.

## Data files

The repository includes `superfamily` mapping files to connect SHA identifiers with labels:
- `superfamily/family_to_superfamily.json`
- `superfamily/sha_to_superfamily.json`
- `superfamily/shas_by_superfamily.json`
- `superfamily/superfamily_id_map.json`

## License

No license specified.
