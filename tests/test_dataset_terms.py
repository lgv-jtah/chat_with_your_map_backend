import threading
import time
from pathlib import Path

from fixtures.datasets import buildings_profile

from cwym_agent.geodata.dataset_terms import DatasetTermIndex, TermHit, normalize, usable_value
from cwym_agent.geodata.tier1 import LoadedDataset, category_values, load_datasets


def _datasets(tmp_path: Path) -> dict[str, LoadedDataset]:
    return load_datasets(buildings_profile(tmp_path).datasets)


def _two_datasets(tmp_path: Path) -> dict[str, LoadedDataset]:
    first = _datasets(tmp_path)["buildings"]
    second_config = first.config.model_copy(
        update={"attributes": {"traeger": first.config.attributes["eigentuemer"].model_copy(update={"label": {"de": "Betreiber"}})}}
    )
    return {"buildings": first, "other": LoadedDataset("other", second_config, [])}


def _index(datasets: dict[str, LoadedDataset], values: dict[str, dict[str, list[str]] | None], **kwargs) -> DatasetTermIndex:
    index = DatasetTermIndex(datasets, lambda d: values[d.key], 100.0, **kwargs)
    index.refresh()
    return index


def _file_values(dataset: LoadedDataset) -> dict[str, list[str]]:
    return category_values(dataset.features or [], dataset.config.attributes)


def test_normalize_folds_umlauts_and_punctuation():
    assert normalize("Münchner-Wohnen, Süß!") == " muenchner wohnen suess "


def test_value_hit_from_file_dataset(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": _file_values(datasets["buildings"])})

    assert index.match("Gebäude von Wohnbau") == [TermHit("buildings", "eigentuemer", "Eigentümer", "Wohnbau")]


def test_hyphenated_and_umlaut_variants_match(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": {"eigentuemer": ["Münchner Wohnen"]}})

    assert [h.value for h in index.match("nur münchner-wohnen zeigen")] == ["Münchner Wohnen"]
    assert [h.value for h in index.match("MUENCHNER WOHNEN")] == ["Münchner Wohnen"]


def test_short_generic_and_numeric_values_never_match(tmp_path):
    datasets = _datasets(tmp_path)
    values = {"eigentuemer": ["LHM", "ja", "Sonstige", "2024", "12.05.2020", "Nicht vorhanden"]}
    index = _index(datasets, {"buildings": values})

    assert index.match("LHM ja sonstige 2024 12.05.2020 nicht vorhanden") == []
    assert not any(usable_value(v) for v in values["eigentuemer"])


def test_value_inside_longer_word_does_not_match(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": {"eigentuemer": ["Wohnbau"]}})

    assert index.match("Wohnbaugesellschaften") == []


def test_only_category_attributes_contribute_values(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": {"energieeffizienzklasse": ["Klasse"], "geschosse": ["Stockwerke"]}})

    assert index.match("Klasse Stockwerke") == []


def test_value_in_two_datasets_is_ambiguous(tmp_path):
    datasets = _two_datasets(tmp_path)
    index = _index(datasets, {"buildings": {"eigentuemer": ["Stadt München"]}, "other": {"traeger": ["Stadt München"]}})

    assert index.match("Stadt München") == []


def test_hits_from_two_datasets_give_nothing(tmp_path):
    datasets = _two_datasets(tmp_path)
    index = _index(datasets, {"buildings": {"eigentuemer": ["Wohnbau"]}, "other": {"traeger": ["Kirche"]}})

    assert index.match("Wohnbau und Kirche") == []


def test_label_hit(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": {}})

    hits = index.match("Gebäude nach Eigentümer")

    assert hits == [TermHit("buildings", "eigentuemer", "Eigentümer", None)]


def test_value_hits_come_before_label_hits(tmp_path):
    datasets = _datasets(tmp_path)
    index = _index(datasets, {"buildings": {"eigentuemer": ["Wohnbau"]}})

    assert [h.value for h in index.match("Eigentümer Wohnbau")] == ["Wohnbau", None]


def test_failed_values_give_labels_only_and_are_retried(tmp_path):
    datasets = _datasets(tmp_path)
    now = [0.0]
    answers: list[dict[str, list[str]] | None] = [None, {"eigentuemer": ["Wohnbau"]}]
    calls: list[float] = []

    def values_for(dataset: LoadedDataset):
        calls.append(now[0])
        return answers.pop(0)

    index = DatasetTermIndex(datasets, values_for, 100.0, clock=lambda: now[0])
    index.refresh()
    assert index.match("Wohnbau") == []
    assert index.match("Eigentümer") != []

    now[0] = 50.0
    index.refresh()
    assert calls == [0.0]

    now[0] = 150.0
    index.refresh()
    assert calls == [0.0, 150.0]
    assert [h.value for h in index.match("Wohnbau")] == ["Wohnbau"]

    index.refresh()
    assert len(calls) == 2


def test_concurrent_refresh_and_match_are_consistent(tmp_path):
    datasets = _two_datasets(tmp_path)
    values = {
        "buildings": {"eigentuemer": ["Münchner Wohnen"]},
        "other": {"traeger": ["Stadtwerke"]},
    }
    fetches: list[str] = []

    def values_for(dataset: LoadedDataset) -> dict[str, list[str]]:
        time.sleep(0.05)
        fetches.append(dataset.key)
        return values[dataset.key]

    index = DatasetTermIndex(datasets, values_for, 100.0)
    errors: list[BaseException] = []
    results: list[list[str]] = []

    def worker() -> None:
        try:
            for _ in range(20):
                index.refresh()
                results.append([h.dataset_key for h in index.match("Gebäude von Münchner Wohnen")])
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert sorted(fetches) == ["buildings", "other"]
    # Before the values are loaded nothing matches; afterwards only one dataset.
    assert all(result in ([], ["buildings"]) for result in results)
    assert results[-1] == ["buildings"]


def test_concurrent_retry_after_failure(tmp_path):
    datasets = _datasets(tmp_path)
    now = [0.0]
    calls: list[bool] = []

    def values_for(dataset: LoadedDataset) -> dict[str, list[str]] | None:
        time.sleep(0.05)
        succeed = len(calls) >= 1
        calls.append(succeed)
        return {"eigentuemer": ["Münchner Wohnen"]} if succeed else None

    index = DatasetTermIndex(datasets, values_for, 100.0, clock=lambda: now[0])
    index.refresh()
    assert calls == [False]
    now[0] = 101.0
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(20):
                index.refresh()
                index.match("Gebäude von Münchner Wohnen")
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert calls == [False, True]
    assert [h.dataset_key for h in index.match("Gebäude von Münchner Wohnen")] == ["buildings"]


def _owner_index(tmp_path, values: list[str]) -> DatasetTermIndex:
    return _index(_datasets(tmp_path), {"buildings": {"eigentuemer": values}})


def test_plural_query_token_matches_value(tmp_path):
    index = _owner_index(tmp_path, ["Kita", "Wohnung"])

    assert [h.value for h in index.match("Kitas in Harthof")] == ["Kita"]
    assert [h.value for h in index.match("Wohnungen")] == ["Wohnung"]


def test_inflected_last_token_of_multi_word_value_matches(tmp_path):
    index = _owner_index(tmp_path, ["Städtische Wohnung"])

    assert [h.value for h in index.match("städtische Wohnungen zeigen")] == ["Städtische Wohnung"]


def test_plural_tolerance_has_limits(tmp_path):
    index = _owner_index(tmp_path, ["Bau", "Kita", "Nein"])

    assert index.match("Baus") == []
    assert index.match("Kitaplatz") == []
    assert index.match("Neinen") == []


def test_plural_of_value_in_two_datasets_gives_nothing(tmp_path):
    datasets = _two_datasets(tmp_path)
    values = {"buildings": {"eigentuemer": ["Kita"]}, "other": {"traeger": ["Kita"]}}

    assert _index(datasets, values).match("Kitas") == []
