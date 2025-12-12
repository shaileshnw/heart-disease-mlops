.PHONY: help setup train test docker-build docker-run deploy monitor clean

help:
	@echo "Available commands:"
	@echo "  setup      Install dependencies"
	@echo "  train      Train models with MLflow"
	@echo "  test       Run tests"
	@echo "  docker-build  Build Docker image"
	@echo "  docker-run    Run Docker container"
	@echo "  deploy     Deploy to Kubernetes"
	@echo "  monitor    Start monitoring stack"
	@echo "  clean      Clean up artifacts"

setup:
	pip install -r requirements.txt
	pip install -r api/requirements_api.txt

train:
	python data/download_data.py
	python src/train_model.py

test:
	pytest tests/ -v --cov=src --cov-report=html

docker-build:
	docker build -t heart-disease-api:latest ./api

docker-run:
	docker run -p 8080:8080 heart-disease-api:latest

deploy:
	kubectl apply -f kubernetes/

monitor:
	docker-compose up -d prometheus grafana

clean:
	rm -rf __pycache__
	rm -rf models/*
	rm -rf mlruns/*
	rm -rf reports/*
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete