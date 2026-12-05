# Run inside the deployment: `docker compose exec app make test` / `make train`
.PHONY: test train diagnose up down logs

test:
	python -m pytest -q tests

diagnose:
	python -m nvda.diagnose

train:
	python -m nvda.train_cli

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f app
