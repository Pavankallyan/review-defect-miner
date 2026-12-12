# Review Defect Miner - common tasks
# Override the interpreter if needed, e.g. make test PY=.venv/bin/python
PY ?= python3

.PHONY: setup test run dashboard clean

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

run:
	$(PY) run.py

dashboard:
	$(PY) -m streamlit run app.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
