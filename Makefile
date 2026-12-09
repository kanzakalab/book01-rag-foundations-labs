PYTHON ?= python3

.PHONY: check
check:
	$(PYTHON) -m unittest discover -s labs -p "test_*.py" -v
