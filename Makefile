# Consensoor Makefile

SPEC_VERSION ?= nightly
COMPTESTS_VERSION ?= nightly
SPEC_TESTS_DIR := tests/spec-tests
DOWNLOAD_REFTESTS := tests/download_reftests.sh
DOWNLOAD_COMPTESTS := tests/download_comptests.sh

VALID_PRESETS := minimal mainnet
VALID_FORKS := phase0 altair bellatrix capella deneb electra fulu gloas heze eip7805 eip8198

# Parse targets: separate known targets from test parameters.
# Words like 'minimal', 'mainnet', fork names, and 'all' are test params.
MAKECMDGOALS ?=
TEST_PARAMS := $(filter all $(VALID_PRESETS) $(VALID_FORKS),$(MAKECMDGOALS))
REAL_TARGETS := $(filter-out $(TEST_PARAMS),$(MAKECMDGOALS))

# Extract preset and fork from test params
PARAM_PRESET := $(firstword $(filter $(VALID_PRESETS),$(TEST_PARAMS)))
PARAM_FORK := $(firstword $(filter $(VALID_FORKS),$(TEST_PARAMS)))

# 'all' means all forks (no filter), which is the default
HAS_ALL := $(filter all,$(TEST_PARAMS))

# Check for unknown params (not a preset, not a fork, not 'all')
UNKNOWN_PARAMS := $(filter-out all $(VALID_PRESETS) $(VALID_FORKS),$(TEST_PARAMS))

.PHONY:                \
	docker             \
	fetch-tests        \
	fetch-comptests    \
	help               \
	test               \
	test-unit          \
	test-fork-choice   \
	test-compliance    \
	all                \
	$(VALID_PRESETS)   \
	$(VALID_FORKS)

# No-op targets so make doesn't error on preset/fork/all words
all $(VALID_PRESETS) $(VALID_FORKS):
	@true

help:
	@echo "Consensoor Makefile"
	@echo ""
	@echo "Usage:"
	@echo "  make test                     # Run minimal tests for all forks"
	@echo "  make test mainnet             # Run mainnet tests for all forks"
	@echo "  make test electra             # Run minimal tests for electra"
	@echo "  make test mainnet electra     # Run mainnet tests for electra"
	@echo "  make test all                 # Run minimal tests for all forks"
	@echo "  make test mainnet all         # Run mainnet tests for all forks"
	@echo ""
	@echo "Presets: $(VALID_PRESETS)"
	@echo "Forks:   $(VALID_FORKS)"
	@echo ""
	@echo "Test vectors:"
	@echo "  make test SPEC_VERSION=nightly-2026-03-19  # Date selector"
	@echo "  make test SPEC_VERSION=nightly-<run_id>    # Pin to run"
	@echo "  make test SPEC_VERSION=v1.7.0-alpha.2      # Release tag"
	@echo ""
	@echo "Fork-choice compliance (pyspec-driven, fulu/gloas):"
	@echo "  make test-compliance gloas       # Run gloas compliance cases"
	@echo "  make test-compliance fulu        # Run fulu compliance cases"
	@echo "  make fetch-comptests             # Download compliance fixtures"
	@echo "  make test-fork-choice            # Run fork-choice + fast-confirmation vectors"
	@echo ""
	@echo "Other targets:"
	@echo "  make fetch-tests     # Download reference tests"
	@echo "  make fetch-comptests # Download compliance reference tests"
	@echo "  make docker          # Build Docker image"

fetch-tests:
	@$(DOWNLOAD_REFTESTS) "$(SPEC_TESTS_DIR)" "$(SPEC_VERSION)"

fetch-comptests:
	@$(DOWNLOAD_COMPTESTS) "$(SPEC_TESTS_DIR)" "$(COMPTESTS_VERSION)"

test: CORES := $(or $(cores),auto)
test: PRESET := $(or $(PARAM_PRESET),$(preset),minimal)
test: FORK := $(or $(PARAM_FORK),$(fork))
test: MAYBE_FORK := $(if $(or $(PARAM_FORK),$(fork)),-k "$(or $(PARAM_FORK),$(fork))")
test: fetch-tests test-unit
	@if [ -n "$(UNKNOWN_PARAMS)" ]; then \
		echo "Error: Unknown parameter(s): $(UNKNOWN_PARAMS)"; \
		echo "Run 'make help' for usage."; \
		exit 1; \
	fi
	@python3 -m pytest           \
		tests/spec/              \
		--verbose                \
		--numprocesses $(CORES)  \
		--preset=$(PRESET)       \
		--spec-tests-dir=$(SPEC_TESTS_DIR)/tests/$(PRESET) \
		-m "not fork_choice"     \
		$(MAYBE_FORK)

# Unit tests (no reference vectors needed).
test-unit:
	@python3 -m pytest tests/unit/ -q -p no:cacheprovider

# Fork-choice + fast-confirmation reference vectors (gloas) driven through
# consensoor's own Store (consensoor/spec/fork_choice.py + fast_confirmation.py).
# ~1 min on 6 cores (each case replays whole epochs of attestations).
test-fork-choice: CORES := $(or $(cores),auto)
test-fork-choice: PRESET := $(or $(PARAM_PRESET),$(preset),minimal)
test-fork-choice: fetch-tests
	@python3 -m pytest           \
		tests/spec/              \
		--verbose                \
		--numprocesses $(CORES)  \
		--preset=$(PRESET)       \
		--spec-tests-dir=$(SPEC_TESTS_DIR)/tests/$(PRESET) \
		-m fork_choice

# Compliance tests are produced by the `comptests.yml` workflow and are
# fork-choice only. Currently runs the pyspec reference implementation; not yet
# wired to consensoor's runtime fork choice.
test-compliance: CORES := $(or $(cores),auto)
test-compliance: PRESET := minimal
test-compliance: FORK := $(or $(PARAM_FORK),$(fork),gloas)
test-compliance: fetch-comptests
	@python3 -m pytest                                                  \
		tests/spec/test_spec_runner.py::TestForkChoiceCompliance        \
		--verbose                                                       \
		--numprocesses $(CORES)                                         \
		--preset=$(PRESET)                                              \
		--spec-tests-dir=$(SPEC_TESTS_DIR)/tests/$(PRESET)              \
		-k "$(FORK)"

docker:
	docker build -t consensoor:latest .


# Catch unknown targets
%:
	@$(MAKE) --no-print-directory help
	@echo "Error: Unknown target '$@'" && exit 1
