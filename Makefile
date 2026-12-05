# Run inside the deployment: `docker compose exec app make test` / `make train`
.PHONY: test train up down logs

test:
	python -m pytest -q tests

train:
	python -m nvda.train_cli

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f app
