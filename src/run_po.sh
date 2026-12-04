#!/usr/bin/env bash
# Chain for the policy-optimisation comparison (new file). Same hyperparameters as GRPO runs A and B.
set -u
cd "$(dirname "$0")/.."; export PYTHONUTF8=1; PY=.venv/Scripts/python.exe
run() { echo "[$(date +%H:%M)] start $2" >> results/log_po_chain.txt
        $PY -W ignore src/train_po.py --algo $1 --out $2 "${@:3}" --micro 8 > results/log_$2.txt 2>&1
        echo "[$(date +%H:%M)] end $2: $(tr '\r' '\n' < results/log_$2.txt | grep -E 'DONE|Traceback' | tail -1)" >> results/log_po_chain.txt
        $PY -W ignore src/report_po.py > /dev/null 2>&1; }      # plots refreshed after every run
A="--lr 2e-4 --beta 0.04 --bf 4 --br 4"; B="--lr 1e-4 --beta 0.1 --bf 4 --br 6"
run drgrpo drgrpo_a $A; run drgrpo drgrpo_b $B; run dapo dapo_a $A; run dapo dapo_b $B
$PY -W ignore src/report_po.py --select >> results/log_po_chain.txt 2>&1
SD=$($PY -c "import json;print(json.load(open('results/selection_po.json'))['selected']['drgrpo'])"); SA=$($PY -c "import json;print(json.load(open('results/selection_po.json'))['selected']['dapo'])")
echo "[$(date +%H:%M)] test evaluation: $SD $SA" >> results/log_po_chain.txt
$PY -W ignore src/eval_model.py drgrpo full $SD/policy > results/log_eval_po.txt 2>&1
$PY -W ignore src/eval_model.py dapo full $SA/policy >> results/log_eval_po.txt 2>&1
$PY -W ignore src/eval_mmlu.py drgrpo:full:$SD/policy dapo:full:$SA/policy >> results/log_eval_po.txt 2>&1
$PY -W ignore src/report_po.py >> results/log_po_chain.txt 2>&1
echo "[$(date +%H:%M)] ALL DONE" >> results/log_po_chain.txt
