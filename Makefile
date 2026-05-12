# Reproduce every figure and table from the data files in data_clean/.
# Usage:  make all            (run every notebook end-to-end)
#         make clean          (delete generated figures and tables)
#         make <one notebook>  (e.g. make 02 / make 08)
#
# Requirements: Python 3.11 with the packages from requirements.txt installed
# and a Jupyter kernel named "python3" (the default).

PY      := python
NBCONV  := $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900

NOTEBOOKS := \
	notebooks/00_audit.ipynb \
	notebooks/02_sentiment_doc_level.ipynb \
	notebooks/03_absa.ipynb \
	notebooks/06_bertopic.ipynb \
	notebooks/07_umap_narrative.ipynb \
	notebooks/08_xcorr_granger.ipynb \
	notebooks/10_predictive_walkforward.ipynb \
	notebooks/11_calibration_and_postmortem.ipynb

.PHONY: all clean 00 02 03 06 07 08 10 11

all: $(NOTEBOOKS)
	@echo "All notebooks executed. See figures/ and tables/ for outputs."

$(NOTEBOOKS):
	$(NBCONV) $@

00: notebooks/00_audit.ipynb
02: notebooks/02_sentiment_doc_level.ipynb
03: notebooks/03_absa.ipynb
06: notebooks/06_bertopic.ipynb
07: notebooks/07_umap_narrative.ipynb
08: notebooks/08_xcorr_granger.ipynb
10: notebooks/10_predictive_walkforward.ipynb
11: notebooks/11_calibration_and_postmortem.ipynb

clean:
	rm -f figures/*.png figures/*.svg
	rm -f tables/T1_*.csv tables/T1_*.md
	rm -f tables/T2_*.csv tables/T2_*.md
	rm -f tables/T3_*.csv
	rm -f tables/T4_*.csv tables/T4_*.md
	rm -f tables/T_*.csv
