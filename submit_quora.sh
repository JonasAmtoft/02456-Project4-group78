#!/bin/sh
### LSF batch job script for DTU HPC (Group 78) - Quora Paraphrase Dataset
#BSUB -q gpua100
#BSUB -J retrieval_quora_group78
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -o outputs/gpu_quora_%J.out
#BSUB -e outputs/gpu_quora_%J.err

set -e

# Create necessary directories
mkdir -p outputs checkpoints/bert_small outputs/attention

echo "=== System and GPU Info ==="
echo "Node: $(hostname)"
nvidia-smi

echo "=== Loading Environment Modules ==="
module load python3/3.10.13
module load cuda/12.1

# DTU HPC python3 module sets PYTHONHOME and PYTHONPATH, which conflict with virtual environments.
unset PYTHONHOME
unset PYTHONPATH

echo "=== Activating Virtual Environment ==="
source .venv/bin/activate

# Remove stale document embedding cache from previous runs/datasets
rm -f checkpoints/document_embeddings.pt checkpoints/bert_small/document_embeddings.pt

echo "=========================================================="
echo " 1. Train DPR from Pretrained BERT-Small on Quora (10 ep)  "
echo "=========================================================="
python3 train_bert.py dataset=quora device=cuda

echo "=========================================================="
echo " 2. Evaluate Retrievers on Quora Paraphrase Retrieval      "
echo "=========================================================="
echo ">>> (A) TF-IDF <<<"
python3 main.py dataset=quora retriever=tf_idf

echo ">>> (B) BM25 <<<"
python3 main.py dataset=quora retriever=bm25

echo ">>> (C) DPR Initialized from BERT-Small <<<"
python3 main.py dataset=quora retriever=dpr_bert model=bert_small device=cuda

echo "=========================================================="
echo " 3. Generate Attention Visualization Maps for Quora       "
echo "=========================================================="
python3 visualize_attention.py --dataset quora --example 0

echo "=== Quora Experiment Completed Successfully ==="
