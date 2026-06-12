.PHONY: test reference selfplay-reference million-selfplay clean build-model backend-smoke

test:
	python -m pytest -q

build-model:
	python -m ghostfighter3.cli build-model --out reference_run

backend-smoke:
	python -m ghostfighter3.cli backend-smoke --num-envs 32 --horizon 16 --steps 50 --torch-threads 1

reference:
	./scripts/run_reference.sh

selfplay-reference:
	./scripts/run_selfplay_reference.sh

million-selfplay:
	./scripts/run_million_selfplay.sh

clean:
	rm -rf runs reference_run reference_run_selfplay tmp*.gif tmp*.png tmp_models tmp_models2 tmp_duel.xml .pytest_cache ghostfighter3/__pycache__ tests/__pycache__
