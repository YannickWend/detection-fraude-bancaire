#!/bin/bash
# attend la fin du walk-forward Spark puis lance ref Spark, passage a l'echelle et synthese
cd /mnt/d/BIGDATA/src
PY=~/bigdata-venv/bin/python
while pgrep -f "train_spark.py wf" >/dev/null; do sleep 10; done
$PY train_spark.py ref > ../results/log_spark_ref.txt 2>&1
$PY scalability.py > ../results/log_scalability.txt 2>&1
$PY compare.py > ../results/log_compare.txt 2>&1
echo ALLDONE >> ../results/log_compare.txt
