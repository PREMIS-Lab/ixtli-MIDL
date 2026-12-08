# The figures and tables of the paper, written from the saved evaluations under IXTLI_OUTPUT.
#   make figures     runs every script of article/ (figures next to their scripts, tables in article/tables)
#   make paper       copies them into the paper's checkout, PAPER (default paper/)
#   make test        the test suite
PY ?= .venv/bin/python
PAPER ?= paper

figures:
	for s in article/figures/make_*.py article/tables/make_*.py; do $(PY) $$s || exit 1; done

paper:
	@test -d $(PAPER) || { echo "no paper checkout at $(PAPER)"; exit 1; }
	cp article/figures/*.pdf $(PAPER)/figures/
	cp article/tables/*.tex $(PAPER)/tables/

test:
	$(PY) -m pytest -q

.PHONY: figures paper test
