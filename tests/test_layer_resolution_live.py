"""Opt-in measurement of layer resolution quality (CHAT-38).

Runs the same queries repeatedly against the real Hamburg catalog and the
real Qwen3 server (the LLM steps are non-deterministic) and reports how
often the intended layer is found. Needs ``CWYM_LIVE_TESTS=1`` and
``CWYM_LAYER_MEASURE=1``. Results are printed and written as JSON to
``$CWYM_MEASURE_OUT`` (default ``/tmp/opencode/chat38_measure_<label>.json``,
label from ``CWYM_MEASURE_LABEL``).

The school queries (strict layer >= 19/20) and "Fahrradstationen"
(StadtRAD >= 2/10) are asserted; the other queries are regression checks that
are reported, not asserted. The Fahrradstationen rate is measured at 11/30
for main and 19/30 for this change (strict StadtRAD-Stationen layer); the
threshold of 2/10 fails falsely in about 1% of runs at p=0.5 and only
guards against the layer not being found at all. Latency of
``resolve_layer`` (median, p90) is printed per query and written to the JSON;
it includes queueing, as the retrieval is serialised across the worker threads.

CHAT-50 measured resolution scoped to a portal's layer ids (as in production,
where ``allowed_layer_ids`` is the portal catalog) with main's code, 6
concurrent workers:

- scoped to the Hamburg test portal (30 ids): "Fahrradstationen" 30/30 StadtRAD
  (asserted >= 27); schools 20/20 strict, Krankenhäuser 10/10, "Bike + Ride"
  10/10 (latency p50 71s, p90 123s under concurrency).
- unscoped "Fahrradstationen", 30 runs: 19-22/30 (the spread is noise).
- scoped to the Munich ASCEND portal (17 ids): 25/25 resolve to a layer of the
  buildings dataset.

Conclusion: scoping to the portal's layers makes the colloquial term resolve
reliably. Offering the portal's layer names in the disambiguation prompt and
reserving candidate slots for the best expansion hit gave no gain (the block
was never picked, 0/245) and were dropped.
"""

import json
import os
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cwym_agent.city_profile import load_profile
from cwym_agent.geodata.real_data_services import RealDataServices
from cwym_agent.geodata.types import LayerMatch

pytestmark = pytest.mark.skipif(
    os.environ.get("CWYM_LIVE_TESTS") != "1" or os.environ.get("CWYM_LAYER_MEASURE") != "1",
    reason="Set CWYM_LIVE_TESTS=1 and CWYM_LAYER_MEASURE=1 to run the layer resolution measurement.",
)

_RUNS = 10
_SCHOOL_QUERIES = ["alle Schulen anzeigen", "Wo finde ich alle Schulen?"]
_REGRESSION_QUERIES = ["Krankenhäuser", "Kitas", "Fahrradstationen", "Fahrradluftstationen", "Bike + Ride"]


def _name(layer: LayerMatch | None) -> str:
    return layer.name.lower() if layer else ""


def _classify_school(layer: LayerMatch | None) -> str:
    name = _name(layer)
    if layer is None:
        return "none"
    if "schulen hamburg" in name:
        return "strict"
    if "schul" in name:
        return "any"
    return "wrong"


def _hit_classifier(is_hit: Callable[[str], bool]) -> Callable[[LayerMatch | None], str]:
    def classify(layer: LayerMatch | None) -> str:
        if layer is None:
            return "none"
        return "hit" if is_hit(_name(layer)) else "wrong"

    return classify


_CLASSIFIERS: dict[str, Callable[[LayerMatch | None], str]] = {
    **{query: _classify_school for query in _SCHOOL_QUERIES},
    "Krankenhäuser": _hit_classifier(lambda n: "krankenh" in n),
    "Kitas": _hit_classifier(lambda n: ("kita" in n or "kinder" in n) and "niedersachsen" not in n and "schleswig" not in n),
    "Fahrradstationen": _hit_classifier(lambda n: "stadtrad-stationen" in n),
    # Negative checks: a query naming an existing layer keeps that layer.
    "Fahrradluftstationen": _hit_classifier(lambda n: "fahrradluft" in n),
    "Bike + Ride": _hit_classifier(lambda n: "bike" in n and "ride" in n),
}


_FIXTURES = Path(__file__).parent / "fixtures"
_HAMBURG_PORTAL_IDS: list[str] = json.loads((_FIXTURES / "hamburg_test_portal_layer_ids.json").read_text())
_MUNICH_PORTAL_IDS: list[str] = json.loads((_FIXTURES / "munich_portal_layer_ids.json").read_text())


def _serialised(service: RealDataServices) -> RealDataServices:
    """The retrieval pipeline is not known to be thread-safe, so only the
    (slow, network-bound) LLM calls run concurrently."""

    lock = threading.Lock()
    original_search = service.layer_search.search

    def locked_search(term: str, allowed_layer_ids=None) -> list[LayerMatch]:
        with lock:
            return original_search(term, allowed_layer_ids=allowed_layer_ids)

    service.layer_search.search = locked_search  # type: ignore[method-assign]
    return service


@pytest.fixture(scope="module")
def real_data_services() -> RealDataServices:
    service = RealDataServices(load_profile("hamburg"))
    service.warm_up()
    return _serialised(service)


def _measure(
    service: RealDataServices,
    queries: list[str],
    runs: int | dict[str, int],
    allowed_layer_ids: list[str] | None,
    label: str,
    classifiers: dict[str, Callable[[LayerMatch | None], str]] | None = None,
) -> dict[str, dict]:
    """Resolves every query ``runs`` times (concurrently), prints and writes
    counts, resolved names and latency (median, p90). Returns per query
    ``{"counts", "names", "median_s", "p90_s"}``."""

    classifiers = classifiers or _CLASSIFIERS
    runs_of = {q: runs if isinstance(runs, int) else runs[q] for q in queries}
    jobs = [query for query in queries for _ in range(runs_of[query])]
    def timed_resolve(query: str) -> tuple[LayerMatch | None, float]:
        started = time.monotonic()
        layer = service.resolve_layer(query, allowed_layer_ids=allowed_layer_ids)
        return layer, time.monotonic() - started

    with ThreadPoolExecutor(6) as pool:
        timed = list(pool.map(timed_resolve, jobs))

    result: dict[str, dict] = {}
    for query in queries:
        rows = [(layer, seconds) for q, (layer, seconds) in zip(jobs, timed) if q == query]
        durations = [seconds for _, seconds in rows]
        counts = Counter(classifiers[query](layer) for layer, _ in rows)
        result[query] = {
            "counts": dict(counts),
            "names": [layer.name if layer else None for layer, _ in rows],
            "median_s": statistics.median(durations),
            "p90_s": statistics.quantiles(durations, n=10)[-1] if len(durations) > 1 else durations[0],
        }
        print(
            f"[{label}] {query}: {dict(counts)} ({len(rows)} runs); "
            f"latency median {result[query]['median_s']:.1f}s p90 {result[query]['p90_s']:.1f}s"
        )
    all_durations = [seconds for _, seconds in timed]
    summary = {
        "median_s": statistics.median(all_durations),
        "p90_s": statistics.quantiles(all_durations, n=10)[-1],
    }
    print(f"[{label}] overall {summary}")

    out_dir = os.environ.get("CWYM_MEASURE_DIR", "/tmp/opencode")
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/chat50_measure_{label}.json", "w", encoding="utf-8") as out:
        json.dump({"queries": result, "summary": summary}, out, ensure_ascii=False, indent=2)
    return result


def test_layer_resolution_measurement(real_data_services: RealDataServices) -> None:
    queries = _SCHOOL_QUERIES + _REGRESSION_QUERIES
    label = os.environ.get("CWYM_MEASURE_LABEL", "run")
    result = _measure(real_data_services, queries, _RUNS, None, f"unscoped_{label}")

    strict = sum(result[query]["counts"].get("strict", 0) for query in _SCHOOL_QUERIES)
    assert strict >= 19, f"strict school layer found in only {strict} of {len(_SCHOOL_QUERIES) * _RUNS} resolutions"
    assert result["Fahrradstationen"]["counts"].get("hit", 0) >= 2


def test_layer_resolution_measurement_scoped(real_data_services: RealDataServices) -> None:
    """CHAT-50: resolution scoped to the Hamburg test portal (30 layers) -
    "Fahrradstationen" must find the StadtRAD layer in >= 27/30; the other
    queries are reported."""

    others = [q for q in _SCHOOL_QUERIES + _REGRESSION_QUERIES if q != "Fahrradstationen"]
    runs = {"Fahrradstationen": 30, **{q: _RUNS for q in others}}
    result = _measure(real_data_services, ["Fahrradstationen", *others], runs, _HAMBURG_PORTAL_IDS, "scoped_hamburg")

    hits = result["Fahrradstationen"]["counts"].get("hit", 0)
    assert hits >= 27, f"StadtRAD found in only {hits}/30 scoped resolutions"


def test_layer_resolution_measurement_unscoped_fahrradstationen(real_data_services: RealDataServices) -> None:
    """CHAT-50: unscoped "Fahrradstationen" over 30 runs, reported against the CHAT-42 baseline of 19/30."""

    _measure(real_data_services, ["Fahrradstationen"], 30, None, "unscoped_fahrradstationen")


_MUNICH_QUERIES = [
    "Zeige nur die Gebäude von Münchner Wohnen",
    "Gebäude von Münchner Wohnen",
    "Gebäude Münchner Wohnen",
    "Kitas in Harthof",
    "Gebäude mit Fernwärme",
]
_MUNICH_RUNS = 5


def test_munich_scoped_measurement() -> None:
    """CHAT-50: the Munich queries scoped to the ASCEND portal (17 layers). Reported, not asserted."""

    service = _serialised(RealDataServices(load_profile("munich")))
    service.warm_up()
    dataset_layers = service.tier1.datasets["buildings"].config.layer_ids
    classifiers = {
        q: (lambda layer: "none" if layer is None else ("dataset" if layer.layer_id in dataset_layers else "other"))
        for q in _MUNICH_QUERIES
    }
    _measure(service, _MUNICH_QUERIES, _MUNICH_RUNS, _MUNICH_PORTAL_IDS, "scoped_munich", classifiers)


def test_munich_dataset_value_measurement() -> None:
    """CHAT-47: a query naming a value of the declared buildings dataset
    resolves to one of the dataset's layers. Reported, not asserted."""

    service = RealDataServices(load_profile("munich"))
    service.warm_up()
    dataset_layers = service.tier1.datasets["buildings"].config.layer_ids
    lock = threading.Lock()
    original_search = service.layer_search.search

    def locked_search(term: str, allowed_layer_ids=None) -> list[LayerMatch]:
        with lock:
            return original_search(term, allowed_layer_ids=allowed_layer_ids)

    service.layer_search.search = locked_search  # type: ignore[method-assign]

    jobs = [query for query in _MUNICH_QUERIES for _ in range(_MUNICH_RUNS)]
    with ThreadPoolExecutor(6) as pool:
        layers = list(pool.map(service.resolve_layer, jobs))

    for query in _MUNICH_QUERIES:
        found = [layer for q, layer in zip(jobs, layers) if q == query]
        in_dataset = sum(1 for layer in found if layer is not None and layer.layer_id in dataset_layers)
        print(f"{query}: {in_dataset}/{_MUNICH_RUNS} in dataset layers; {Counter(l.name if l else None for l in found)}")
