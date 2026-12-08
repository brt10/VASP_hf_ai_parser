#!/bin/sh
# Regenerate the reference outputs for this example (run from this folder).
set -e
LABELS="N1=301 N2=300 Ga1=38 Ga2=110 Ga3=113 Ga4=128 Ga5=92 Ga6=146"

mkdir -p expected && cd expected
python ../../../HFparser.py -o ../OUTCAR -cut 15 -axis c a -labels $LABELS > screen_output.txt
cd ..

mkdir -p expected_md300 && cd expected_md300
python ../../../HFparser.py -o ../OUTCAR -md 300 -iso False -matrix False > screen_output.txt
cd ..
