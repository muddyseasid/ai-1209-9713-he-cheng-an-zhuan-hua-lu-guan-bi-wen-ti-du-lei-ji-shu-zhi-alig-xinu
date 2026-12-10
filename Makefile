.PHONY: test demo bench fault-replay resume-replay resume-bench serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli demo

bench:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli fault-replay

resume-replay:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli resume-replay

resume-bench:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli resume-bench --items 1000

serve:
	PYTHONPATH=src python3 -m reformer_tube_acc.cli serve --host 0.0.0.0 --port 8000
