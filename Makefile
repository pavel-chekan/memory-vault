SHELL := /bin/sh
.DEFAULT_GOAL := help

LLAMA_BIN ?= llama-server
LLAMA_MODEL ?= models/Qwen3-Embedding-0.6B-Q8_0.gguf
LLAMA_HOST ?= 127.0.0.1
LLAMA_PORT ?= 8081
LLAMA_EXTRA_ARGS ?=
LLAMA_START_TIMEOUT ?= 120
LLAMA_STOP_TIMEOUT ?= 10
RUN_DIR ?= .run
LLAMA_PID_FILE ?= $(RUN_DIR)/llama-server.pid
LLAMA_LOG_FILE ?= $(RUN_DIR)/llama-server.log
COMPOSE ?= docker compose

.PHONY: help up down llama-start llama-stop llama-status llama-logs

help: ## Show available targets and descriptions
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

up: ## Start all compose services and the local llama-server
	$(COMPOSE) up -d
	@$(MAKE) --no-print-directory llama-start

down: ## Stop the local llama-server and compose services (volumes preserved)
	@$(MAKE) --no-print-directory llama-stop || true
	$(COMPOSE) down

llama-start: ## Start the local llama-server in the background
	@set -eu; \
	BIN="$(LLAMA_BIN)"; \
	MODEL="$(LLAMA_MODEL)"; \
	HOST="$(LLAMA_HOST)"; \
	PORT="$(LLAMA_PORT)"; \
	PID_FILE="$(LLAMA_PID_FILE)"; \
	LOG_FILE="$(LLAMA_LOG_FILE)"; \
	RUN_DIR="$(RUN_DIR)"; \
	START_TIMEOUT="$(LLAMA_START_TIMEOUT)"; \
	BASE="$$(basename "$$BIN")"; \
	validate_positive_int() { case "$$2" in ''|*[!0-9]*) echo "$$1 must be a positive integer, got: $$2" >&2; return 1 ;; esac; if [ "$$2" -eq 0 ]; then echo "$$1 must be a positive integer, got: $$2" >&2; return 1; fi; }; \
	if ! validate_positive_int LLAMA_START_TIMEOUT "$$START_TIMEOUT"; then exit 1; fi; \
	is_numeric() { case "$$1" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }; \
	proc_cmd() { c=$$(ps -p "$$1" -o command= 2>/dev/null || true); if [ -z "$$c" ]; then c=$$(ps -p "$$1" -o args= 2>/dev/null || true); fi; printf '%s\n' "$$c"; }; \
	health() { curl -fsS --max-time "$$1" "http://$$HOST:$$PORT/health" >/dev/null 2>&1; }; \
	warmup() { curl -fsS --max-time "$$1" -H 'Content-Type: application/json' -d '{"input":"warmup"}' "http://$$HOST:$$PORT/v1/embeddings" >/dev/null 2>&1; }; \
	if ! command -v curl >/dev/null 2>&1; then \
	  echo "llama-start: curl is required but was not found on PATH" >&2; \
	  exit 1; \
	fi; \
	if [ -f "$$PID_FILE" ]; then \
	  PID="$$(tr -d '[:space:]' < "$$PID_FILE" 2>/dev/null || true)"; \
	  if is_numeric "$$PID" && kill -0 "$$PID" 2>/dev/null; then \
	    CMD="$$(proc_cmd "$$PID")"; \
	    case "$$CMD" in \
	      *"$$BASE"*) \
	        if health 2 && warmup 30; then \
	          echo "llama-server already running (pid $$PID) at http://$$HOST:$$PORT"; \
	          exit 0; \
	        fi; \
	        echo "llama-start: llama-server pid $$PID is running but not ready at http://$$HOST:$$PORT; check 'make llama-logs' or stop it with 'make llama-stop'" >&2; \
	        exit 1 ;; \
	    esac; \
	  fi; \
	  rm -f "$$PID_FILE"; \
	fi; \
	if health 2 && warmup 30; then \
	  echo "llama-start: an unmanaged server already serves embeddings at http://$$HOST:$$PORT; skipping start"; \
	  exit 0; \
	fi; \
	if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$$PORT" -sTCP:LISTEN >/dev/null 2>&1; then \
	  echo "llama-start: port in use: $$PORT is already listening; set LLAMA_PORT=<port> to use another port" >&2; \
	  exit 1; \
	fi; \
	if [ ! -f "$$MODEL" ]; then \
	  echo "llama-start: model file not found: $$MODEL" >&2; \
	  echo "Download Qwen3-Embedding-0.6B-Q8_0.gguf (~639 MB) from Hugging Face repo Qwen/Qwen3-Embedding-0.6B-GGUF into models/ (or set LLAMA_MODEL=...)" >&2; \
	  exit 1; \
	fi; \
	BIN_PATH="$$(command -v "$$BIN" 2>/dev/null || true)"; \
	if [ -z "$$BIN_PATH" ] || [ ! -x "$$BIN_PATH" ]; then \
	  echo "llama-start: llama-server binary not found or not executable: $$BIN" >&2; \
	  echo "Install llama.cpp so llama-server is on PATH, or set LLAMA_BIN=/path/to/llama-server" >&2; \
	  exit 1; \
	fi; \
	mkdir -p "$$RUN_DIR" "$$(dirname "$$PID_FILE")" "$$(dirname "$$LOG_FILE")"; \
	nohup "$$BIN" -m "$$MODEL" --embedding --pooling last -ub 8192 --host "$$HOST" --port "$$PORT" $(LLAMA_EXTRA_ARGS) </dev/null >>"$$LOG_FILE" 2>&1 & \
	PID=$$!; \
	echo "$$PID" > "$$PID_FILE"; \
	deadline=$$(($$(date +%s) + START_TIMEOUT)); \
	while :; do \
	  if ! kill -0 "$$PID" 2>/dev/null; then \
	    echo "llama-start: llama-server exited during startup; last 40 log lines:" >&2; \
	    tail -n 40 "$$LOG_FILE" >&2 2>/dev/null || true; \
	    rm -f "$$PID_FILE"; \
	    exit 1; \
	  fi; \
	  now=$$(date +%s); \
	  remaining=$$((deadline - now)); \
	  if [ "$$remaining" -le 0 ]; then break; fi; \
	  hmax=$$remaining; \
	  if [ "$$hmax" -gt 2 ]; then hmax=2; fi; \
	  if [ "$$hmax" -lt 1 ]; then hmax=1; fi; \
	  if health "$$hmax"; then \
	    now=$$(date +%s); \
	    remaining=$$((deadline - now)); \
	    if [ "$$remaining" -le 0 ]; then break; fi; \
	    wmax=$$remaining; \
	    if [ "$$wmax" -gt 30 ]; then wmax=30; fi; \
	    if [ "$$wmax" -lt 1 ]; then wmax=1; fi; \
	    if warmup "$$wmax"; then \
	      echo "llama-server started (pid $$PID) at http://$$HOST:$$PORT; log: $$LOG_FILE"; \
	      exit 0; \
	    fi; \
	  fi; \
	  now=$$(date +%s); \
	  remaining=$$((deadline - now)); \
	  if [ "$$remaining" -le 0 ]; then break; fi; \
	  sleep 1; \
	done; \
	echo "llama-start: llama-server did not become ready within $${START_TIMEOUT}s; stopping pid $$PID" >&2; \
	kill -TERM "$$PID" 2>/dev/null || true; \
	sleep 1; \
	if kill -0 "$$PID" 2>/dev/null; then kill -KILL "$$PID" 2>/dev/null || true; fi; \
	rm -f "$$PID_FILE"; \
	echo "llama-start: last 40 log lines:" >&2; \
	tail -n 40 "$$LOG_FILE" >&2 2>/dev/null || true; \
	exit 1

llama-stop: ## Stop the managed local llama-server
	@set -eu; \
	BIN="$(LLAMA_BIN)"; \
	PID_FILE="$(LLAMA_PID_FILE)"; \
	STOP_TIMEOUT="$(LLAMA_STOP_TIMEOUT)"; \
	BASE="$$(basename "$$BIN")"; \
	validate_positive_int() { case "$$2" in ''|*[!0-9]*) echo "$$1 must be a positive integer, got: $$2" >&2; return 1 ;; esac; if [ "$$2" -eq 0 ]; then echo "$$1 must be a positive integer, got: $$2" >&2; return 1; fi; }; \
	if ! validate_positive_int LLAMA_STOP_TIMEOUT "$$STOP_TIMEOUT"; then exit 1; fi; \
	is_numeric() { case "$$1" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }; \
	proc_cmd() { c=$$(ps -p "$$1" -o command= 2>/dev/null || true); if [ -z "$$c" ]; then c=$$(ps -p "$$1" -o args= 2>/dev/null || true); fi; printf '%s\n' "$$c"; }; \
	if [ ! -f "$$PID_FILE" ]; then \
	  echo "llama-stop: no pidfile at $$PID_FILE; llama-server is not running"; \
	  exit 0; \
	fi; \
	PID="$$(tr -d '[:space:]' < "$$PID_FILE" 2>/dev/null || true)"; \
	if ! is_numeric "$$PID" || ! kill -0 "$$PID" 2>/dev/null; then \
	  echo "llama-stop: stale pidfile; removing $$PID_FILE"; \
	  rm -f "$$PID_FILE"; \
	  exit 0; \
	fi; \
	CMD="$$(proc_cmd "$$PID")"; \
	case "$$CMD" in \
	  *"$$BASE"*) ;; \
	  *) \
	    echo "llama-stop: refusing to kill pid $$PID (not $$BASE); removing stale pidfile $$PID_FILE" >&2; \
	    rm -f "$$PID_FILE"; \
	    exit 0 ;; \
	esac; \
	kill -TERM "$$PID" 2>/dev/null || true; \
	deadline=$$(($$(date +%s) + STOP_TIMEOUT)); \
	while kill -0 "$$PID" 2>/dev/null; do \
	  now=$$(date +%s); \
	  remaining=$$((deadline - now)); \
	  if [ "$$remaining" -le 0 ]; then break; fi; \
	  sleep 1; \
	done; \
	if kill -0 "$$PID" 2>/dev/null; then \
	  kill -KILL "$$PID" 2>/dev/null || true; \
	  kill_deadline=$$(($$(date +%s) + 5)); \
	  while kill -0 "$$PID" 2>/dev/null; do \
	    now=$$(date +%s); \
	    remaining=$$((kill_deadline - now)); \
	    if [ "$$remaining" -le 0 ]; then break; fi; \
	    sleep 1; \
	  done; \
	fi; \
	if kill -0 "$$PID" 2>/dev/null; then \
	  echo "llama-stop: failed to stop pid $$PID" >&2; \
	  exit 1; \
	fi; \
	rm -f "$$PID_FILE"; \
	echo "llama-stop: stopped llama-server (pid $$PID)"

llama-status: ## Show the local llama-server status
	@set -eu; \
	BIN="$(LLAMA_BIN)"; \
	HOST="$(LLAMA_HOST)"; \
	PORT="$(LLAMA_PORT)"; \
	PID_FILE="$(LLAMA_PID_FILE)"; \
	LOG_FILE="$(LLAMA_LOG_FILE)"; \
	BASE="$$(basename "$$BIN")"; \
	is_numeric() { case "$$1" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }; \
	proc_cmd() { c=$$(ps -p "$$1" -o command= 2>/dev/null || true); if [ -z "$$c" ]; then c=$$(ps -p "$$1" -o args= 2>/dev/null || true); fi; printf '%s\n' "$$c"; }; \
	if [ -f "$$PID_FILE" ]; then \
	  PID="$$(tr -d '[:space:]' < "$$PID_FILE" 2>/dev/null || true)"; \
	  if is_numeric "$$PID" && kill -0 "$$PID" 2>/dev/null; then \
	    CMD="$$(proc_cmd "$$PID")"; \
	    case "$$CMD" in \
	      *"$$BASE"*) \
	        echo "llama-server: running (pid $$PID)"; \
	        echo "  url: http://$$HOST:$$PORT"; \
	        if curl -fsS --max-time 2 "http://$$HOST:$$PORT/health" >/dev/null 2>&1; then \
	          echo "  health: ok"; \
	        else \
	          echo "  health: unreachable"; \
	        fi; \
	        echo "  log: $$LOG_FILE"; \
	        exit 0 ;; \
	      *) \
	        echo "llama-server: stale/foreign pidfile $$PID_FILE (pid $$PID is not $$BASE)"; \
	        echo "  url: http://$$HOST:$$PORT"; \
	        echo "  log: $$LOG_FILE"; \
	        exit 0 ;; \
	    esac; \
	  fi; \
	fi; \
	echo "llama-server: not running"; \
	echo "  url: http://$$HOST:$$PORT"; \
	echo "  log: $$LOG_FILE"; \
	exit 0

llama-logs: ## Follow the local llama-server log
	@if [ -f "$(LLAMA_LOG_FILE)" ]; then \
	  tail -n 100 -f "$(LLAMA_LOG_FILE)"; \
	else \
	  echo "llama-logs: no log file at $(LLAMA_LOG_FILE)"; \
	  exit 0; \
	fi
