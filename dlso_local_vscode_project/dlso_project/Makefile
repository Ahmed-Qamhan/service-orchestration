demo:
	python -m dlso.cli.generate_data --config configs/base.yaml --out data/generated
	python -m dlso.cli.build_labels --config configs/base.yaml --data-dir data/generated --out-dir artifacts/labels
	python -m dlso.cli.train --config configs/base.yaml --data-dir data/generated --labels-dir artifacts/labels --out-dir artifacts/model
	python -m dlso.cli.evaluate --config configs/base.yaml --data-dir data/generated --labels-dir artifacts/labels --model-dir artifacts/model --out-dir artifacts/eval
