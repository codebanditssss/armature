PYTHON := .venv/bin/python
CONFIG ?= configs/gmi-pilot.json
RUN ?=

.PHONY: setup db-up db-down data eval score test integration reviewer
setup:
	test -x $(PYTHON) || uv venv .venv
	uv pip install --python $(PYTHON) -r requirements.lock -e ".[test]"

db-up:
	$(PYTHON) scripts/database.py

db-down:
	$(PYTHON) scripts/database.py down

data:
	$(PYTHON) -m armature.runner data

eval:
	$(PYTHON) -m armature.runner eval --config "$(CONFIG)" $(if $(RUN),--output "$(RUN)",)

score:
	$(PYTHON) -m armature.runner score --output "$(RUN)"

test:
	$(PYTHON) -m pytest -q -m "not integration"

integration:
	ARMATURE_INTEGRATION=1 $(PYTHON) -m pytest -q -m integration

local-setup:
	$(PYTHON) scripts/local_runtime.py download

local-serve:
	$(PYTHON) scripts/local_runtime.py serve

local-health:
	$(PYTHON) scripts/local_runtime.py health

reviewer-setup: setup
	uv pip install --python $(PYTHON) -r reviewer/requirements.txt
	$(PYTHON) -m reviewer.build_database

reviewer:
	$(PYTHON) -m reviewer.launch

reviewer-test:
	ARMATURE_DB_URI=bolt://127.0.0.1:17688 $(PYTHON) -m pytest reviewer/test_workflow.py reviewer/test_scope.py reviewer/test_draft_review.py reviewer/test_gmi_retry.py -q
