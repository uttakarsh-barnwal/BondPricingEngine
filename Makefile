IMAGE ?= bondengine:latest
PYTHON ?= python3

.PHONY: build run test bench

build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm $(IMAGE)

test:
	$(PYTHON) -m pytest

bench:
	PYTHONPATH=src $(PYTHON) -m bondengine.bench
