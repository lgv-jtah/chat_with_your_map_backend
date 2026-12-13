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
"""

import json
import os
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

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


@pytest.fixture(scope="module")
def real_data_services() -> RealDataServices:
    service = RealDataServices(load_profile("hamburg"))
    service.warm_up()
    # The retrieval pipeline is not known to be thread-safe, so only the
    # (slow, network-bound) LLM calls run concurrently.
    lock = threading.Lock()
    original_search = service.layer_search.search

    def locked_search(term: str, allowed_layer_ids=None) -> list[LayerMatch]:
        with lock:
            return original_search(term, allowed_layer_ids=allowed_layer_ids)

    service.layer_search.search = locked_search  # type: ignore[method-assign]
    return service


def test_layer_resolution_measurement(real_data_services: RealDataServices) -> None:
    queries = _SCHOOL_QUERIES + _REGRESSION_QUERIES
    jobs = [query for query in queries for _ in range(_RUNS)]

    def timed_resolve(query: str) -> tuple[LayerMatch | None, float]:
        started = time.monotonic()
        layer = real_data_services.resolve_layer(query)
        return layer, time.monotonic() - started

    with ThreadPoolExecutor(6) as pool:
        timed = list(pool.map(timed_resolve, jobs))
    layers = [layer for layer, _ in timed]
    durations: dict[str, list[float]] = {query: [] for query in queries}
    for query, (_, seconds) in zip(jobs, timed):
        durations[query].append(seconds)

    latency = {
        q: {"median_s": statistics.median(d), "p90_s": statistics.quantiles(d, n=10)[-1]}
        for q, d in durations.items()
    }
    counts: dict[str, Counter[str]] = {query: Counter() for query in queries}
    names: dict[str, list[str | None]] = {query: [] for query in queries}
    for query, layer in zip(jobs, layers):
        counts[query][_CLASSIFIERS[query](layer)] += 1
        names[query].append(layer.name if layer else None)

    labels = {q: ("strict", "any", "none", "wrong") if q in _SCHOOL_QUERIES else ("hit", "none", "wrong") for q in queries}
    for query in queries:
        cells = "/".join(str(counts[query][label]) for label in labels[query])
        print(
            f"{query}: {cells} ({'/'.join(labels[query])}); "
            f"latency median {latency[query]['median_s']:.1f}s p90 {latency[query]['p90_s']:.1f}s"
        )

    label = os.environ.get("CWYM_MEASURE_LABEL", "run")
    out_path = os.environ.get("CWYM_MEASURE_OUT", f"/tmp/opencode/chat38_measure_{label}.json")
    with open(out_path, "w", encoding="utf-8") as out:
        json.dump(
            {q: {"counts": dict(counts[q]), "names": names[q], **latency[q]} for q in queries}, out, ensure_ascii=False, indent=2
        )

    strict = sum(counts[query]["strict"] for query in _SCHOOL_QUERIES)
    assert strict >= 19, f"strict school layer found in only {strict} of {len(_SCHOOL_QUERIES) * _RUNS} resolutions"
    assert counts["Fahrradstationen"]["hit"] >= 2, f"StadtRAD found in only {counts['Fahrradstationen']['hit']}/{_RUNS}"


_MUNICH_QUERIES = [
    "Zeige nur die Gebäude von Münchner Wohnen",
    "Gebäude von Münchner Wohnen",
    "Gebäude Münchner Wohnen",
    "Kitas in Harthof",
    "Gebäude mit Fernwärme",
]
_MUNICH_RUNS = 5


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
