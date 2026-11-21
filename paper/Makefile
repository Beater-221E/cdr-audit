.PHONY: all pdf check package tidy clean
PYTHON ?= python3

all: pdf

pdf:
	bash build.sh

check:
	$(PYTHON) scripts/check_repository.py

package: check
	$(PYTHON) scripts/package_overleaf.py

tidy:
	$(PYTHON) scripts/clean_generated.py

clean:
	$(PYTHON) scripts/clean_generated.py --all

