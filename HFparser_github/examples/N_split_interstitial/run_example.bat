@echo off
rem Regenerate the reference outputs for this example (run from this folder, Windows).
set LABELS=N1=301 N2=300 Ga1=38 Ga2=110 Ga3=113 Ga4=128 Ga5=92 Ga6=146

if not exist expected mkdir expected
cd expected
python ..\..\..\HFparser.py -o ..\OUTCAR -cut 15 -axis c a -labels %LABELS% > screen_output.txt
cd ..

if not exist expected_md300 mkdir expected_md300
cd expected_md300
python ..\..\..\HFparser.py -o ..\OUTCAR -md 300 -iso False -matrix False > screen_output.txt
cd ..
