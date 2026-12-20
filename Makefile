PYTHON ?= python
.PHONY: setup check test physics demo figures

setup:
	$(PYTHON) -m pip install -r requirements.txt

check:
	$(PYTHON) -m tabletop.verify
	$(PYTHON) -m studies.verify

test:
	$(PYTHON) -m pytest -q

physics:
	V4_PHYSICS=1 $(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m tabletop demo --gif

figures:
	$(PYTHON) -m studies.figures
