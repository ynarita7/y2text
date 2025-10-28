.PHONY: build run sh clean

build:
	docker compose build

run:
	# URL=... を指定
	docker compose run --rm app $(URL)

sh:
	docker compose run --rm app bash

clean:
	docker compose down -v --remove-orphans
