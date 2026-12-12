"""Values and attribute labels of the declared datasets, matched against a
query (CHAT-47).

A layer's catalog document only describes the layer, not the values of its
objects ("Münchner Wohnen" is an owner, not a layer name). This index lets
layer resolution notice that a query names such a value or attribute of
exactly one declared dataset, so that dataset's layer becomes a candidate.
"""

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from cwym_agent.geodata.tier1 import LoadedDataset

logger = logging.getLogger(__name__)

_MIN_VALUE_LENGTH = 4
_MIN_LABEL_LENGTH = 6
# Values that carry no information about a dataset.
_GENERIC_VALUES = {"ja", "nein", "true", "false", "keine", "sonstige", "unbekannt", "vorhanden", "nicht vorhanden"}
_FOLDS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
# Inflection endings a query word may carry on top of a stored value
# ("Kitas" for "Kita"); only for values long enough that this is not noise.
_PLURAL_SUFFIXES = ("s", "n", "en", "e")
_MIN_INFLECTABLE_LENGTH = 4
_NUMERIC = re.compile(r"[\d\s]+")


def normalize(text: str) -> str:
    """Casefolded, umlauts folded, punctuation as spaces, padded with one
    space each side so ``f" {term} " in normalize(query)`` is a whole-word
    match (``DatasetTermIndex.match`` additionally tolerates plural endings
    on the query side)."""

    folded = text.casefold().translate(_FOLDS)
    return f" {_NON_ALNUM.sub(' ', folded).strip()} "


def usable_value(value: str) -> bool:
    """Whether a stored value is distinctive enough to match a query on.
    Short codes (e.g. "LHM") are dropped on purpose: they collide with
    ordinary words too easily."""

    term = normalize(value).strip()
    return len(term) >= _MIN_VALUE_LENGTH and not _NUMERIC.fullmatch(term) and term not in _GENERIC_VALUES


@dataclass(frozen=True)
class TermHit:
    dataset_key: str
    attribute: str
    label: str
    value: str | None
    """The matched value, or None when the attribute's label matched."""


class DatasetTermIndex:
    def __init__(
        self,
        datasets: dict[str, LoadedDataset],
        values_for: Callable[[LoadedDataset], dict[str, list[str]] | None],
        retry_after: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        """:param values_for: known values per attribute of a dataset, or
        None when they could not be fetched (retried after ``retry_after``
        seconds)."""

        self._datasets = datasets
        self._values_for = values_for
        self._retry_after = retry_after
        self._clock = clock
        self._values: dict[str, dict[str, list[str]]] = {}
        self._failed_at: dict[str, float] = {}
        self._lock = threading.Lock()
        # normalised value -> hits; rebuilt on refresh
        self._value_terms: dict[str, list[TermHit]] = {}
        self._label_terms: dict[str, list[TermHit]] = self._build_label_terms()

    def refresh(self) -> None:
        """Fetches the values of datasets that have none yet. Safe to call
        from concurrent requests."""

        # Cheap check without the lock: the common case is nothing to do.
        if not self._needs_fetch():
            return
        with self._lock:
            changed = False
            for key in self._fetchable_keys():
                values = self._values_for(self._datasets[key])
                if values is None:
                    self._failed_at[key] = self._clock()
                    continue
                self._failed_at.pop(key, None)
                self._values[key] = values
                changed = True
            if changed:
                # Replaced as a whole, never mutated, so match() can read it
                # without the lock.
                self._value_terms = self._build_value_terms()

    def _fetchable_keys(self) -> list[str]:
        # Also runs without the lock: every shared dict is read with a single
        # .get(), as another thread may pop or add keys between two reads.
        now = self._clock()
        keys = []
        for key in list(self._datasets):
            if self._values.get(key) is not None:
                continue
            failed_at = self._failed_at.get(key)
            if failed_at is None or now - failed_at >= self._retry_after:
                keys.append(key)
        return keys

    def _needs_fetch(self) -> bool:
        return bool(self._fetchable_keys())

    def match(self, query: str) -> list[TermHit]:
        """Hits of values (longest first), then attribute labels, all from
        one dataset - otherwise nothing, as the query is not about one."""

        padded = normalize(query)
        tokens = padded.split()
        value_terms = self._value_terms
        values = sorted(value_terms, key=len, reverse=True)
        value_hits = [hit for term in values if _contains_term(tokens, term.split()) for hit in value_terms[term]]
        label_hits = [hit for term, hits in self._label_terms.items() if f" {term} " in padded for hit in hits]
        hits = value_hits + label_hits
        if len({hit.dataset_key for hit in hits}) != 1:
            return []
        return hits

    def _build_value_terms(self) -> dict[str, list[TermHit]]:
        terms: dict[str, list[TermHit]] = {}
        for key, per_attribute in self._values.items():
            attributes = self._datasets[key].config.attributes
            for attribute, values in per_attribute.items():
                config = attributes.get(attribute)
                if config is None or config.type != "category":
                    continue
                for value in values:
                    if usable_value(value):
                        hit = TermHit(key, attribute, _label(config.label), value)
                        terms.setdefault(normalize(value).strip(), []).append(hit)
        # A value present in several datasets does not identify one.
        return {term: hits for term, hits in terms.items() if len({h.dataset_key for h in hits}) == 1}

    def _build_label_terms(self) -> dict[str, list[TermHit]]:
        terms: dict[str, list[TermHit]] = {}
        for key, dataset in self._datasets.items():
            for attribute, config in dataset.config.attributes.items():
                label = _label(config.label)
                term = normalize(label).strip()
                if len(term) >= _MIN_LABEL_LENGTH:
                    terms.setdefault(term, []).append(TermHit(key, attribute, label, None))
        return terms


def _token_matches(query_token: str, value_token: str) -> bool:
    if query_token == value_token:
        return True
    return len(value_token) >= _MIN_INFLECTABLE_LENGTH and any(
        query_token == value_token + suffix for suffix in _PLURAL_SUFFIXES
    )


def _contains_term(tokens: list[str], term: list[str]) -> bool:
    """Whether ``term`` occurs as a contiguous run of whole query tokens,
    each token optionally carrying a plural ending."""

    size = len(term)
    return any(
        all(_token_matches(q, v) for q, v in zip(tokens[start : start + size], term))
        for start in range(len(tokens) - size + 1)
    )


def _label(labels: dict[str, str]) -> str:
    return labels.get("de") or next(iter(labels.values()))
