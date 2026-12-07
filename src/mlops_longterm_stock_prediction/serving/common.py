import logging
import os
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

log = logging.getLogger("serving")

RETRY_SECONDS = 15.0
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


def build_info() -> dict:
    return {
        "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "service_version": os.environ.get("SERVICE_VERSION", "0.1.0"),
    }


class LoadError(RuntimeError):
    """A load failure whose details go into the /health/ready body."""

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details


class Readiness:
    def __init__(self):
        self._ready = threading.Event()
        self.reason = "loading"
        self.details: dict = {}
        self.info: dict = {}
        self.resources: dict = {}
        self.attempts = 0

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def set_ready(self, info: dict, resources: dict) -> None:
        self.info, self.resources = info, resources
        self.reason, self.details = "ok", {}
        self._ready.set()

    def set_failed(self, error: Exception) -> None:
        self.reason = f"{type(error).__name__}: {error}"
        # Only LoadError details: other exceptions (e.g. DatabricksError) have a
        # `details` attribute that is not JSON.
        self.details = error.details if isinstance(error, LoadError) else {}

    def wait(self, timeout: float) -> bool:
        return self._ready.wait(timeout)


# The loader returns (info for /health/ready, objects the endpoints use).
Loader = Callable[[], tuple[dict, dict]]


def run_loader(
    state: Readiness, load: Loader, retry_seconds: float, stop: threading.Event
) -> None:
    while not stop.is_set():
        state.attempts += 1
        started = time.perf_counter()
        log.info("load attempt %d", state.attempts)
        try:
            info, resources = load()
        except Exception as error:  # noqa: BLE001 - any failure means not ready
            state.set_failed(error)
            log.warning(
                "load attempt %d failed after %.1fs: %s",
                state.attempts,
                time.perf_counter() - started,
                state.reason,
            )
            stop.wait(retry_seconds)
            continue
        state.set_ready(info, resources)
        log.info("ready after %.1fs: %s", time.perf_counter() - started, info)
        return


class Metrics:
    """One registry per app, so tests can build several apps in one process."""

    def __init__(self, service: str):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "http_requests_total",
            "HTTP requests by path and status",
            ["path", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency",
            ["path"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        Gauge(
            "service_info",
            "Build of the running service",
            ["service", "git_commit", "service_version"],
            registry=self.registry,
        ).labels(service=service, **build_info()).set(1)


# Unknown paths share one label, so a scan cannot blow up the label cardinality.
def route_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "other")


def create_service(
    service: str,
    load: Loader,
    retry_seconds: float = RETRY_SECONDS,
) -> FastAPI:
    # uvicorn configures only its own loggers; without this the loader is silent.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    state = Readiness()
    metrics = Metrics(service)
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        thread = threading.Thread(
            target=run_loader,
            args=(state, load, retry_seconds, stop),
            name=f"{service}-loader",
            daemon=True,
        )
        thread.start()
        yield
        stop.set()

    app = FastAPI(title=service, lifespan=lifespan)
    app.state.readiness = state
    app.state.metrics = metrics

    @app.middleware("http")
    async def observe(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        path = route_path(request)
        metrics.requests.labels(path=path, status=str(response.status_code)).inc()
        metrics.latency.labels(path=path).observe(time.perf_counter() - started)
        return response

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "live", "service": service, **build_info()}

    @app.get("/health/ready")
    def ready():
        body = {"service": service, **build_info(), "attempts": state.attempts}
        if not state.ready:
            body |= {"status": "not ready", "reason": state.reason, **state.details}
            return JSONResponse(body, status_code=503)
        return {**body, "status": "ready", **state.info}

    @app.get("/metrics")
    def scrape() -> Response:
        return Response(
            generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    return app


def not_ready_response(state: Readiness) -> JSONResponse:
    return JSONResponse(
        {"detail": f"service not ready: {state.reason}"}, status_code=503
    )
