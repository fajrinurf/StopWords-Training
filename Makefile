.PHONY: setup test lint format run-api run-ui

setup:
	pip install -r requirements.txt
	python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

test:
	PYTHONPATH=src pytest tests/ --cov=indonesian_nlp --cov-report=term-missing

lint:
	black --check src app tests
	isort --check src app tests
	pylint src app tests

format:
	black src app tests
	isort src app tests

run-api:
	PYTHONPATH=src uvicorn app.api:app --reload

run-ui:
	PYTHONPATH=src streamlit run app/ui.py

docs:
	mkdocs build

clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf .mypy_cache
