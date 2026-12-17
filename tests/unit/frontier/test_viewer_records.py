from edgar_study.frontier.complexity import fitted_rows, pareto_front
from edgar_study.frontier.viewer_records import front_records, project_front, provenance_record


def _wave():
    return {
        "baseline_exploration": {"mse": 2.86, "score": 28.65, "parameters": 5},
        "episodes": [
            {
                "node": "idea-1",
                "candidates": [
                    {
                        "status": "fitted",
                        "proposal": {
                            "equation": "b + a*exp(-0.5*(wrap(theta-m)/s)**2)",
                            "initial": {"b": 1, "a": 1, "m": 1, "s": 0.5},
                        },
                        "metrics": {"mse": 2.5, "parameters": 4, "score": 25.04},
                    },
                    {
                        "status": "fitted",
                        "proposal": {"equation": "b + a*cos(theta)", "initial": {"b": 1, "a": 1}},
                        "metrics": {"mse": 2.8, "parameters": 2, "score": 28.02},
                    },
                ],
            }
        ],
    }


def _charts():
    return {
        "rows": [
            {
                "name": "a row",
                "equation": "b + a*cos(theta)",
                "mse": 2.5,
                "curves": [[1, 2, 1]],
            }
        ]
    }


def test_front_records_keep_legacy_order_with_distinct_recorded_and_refit_lanes():
    records = front_records(_wave(), _charts())
    assert [record["rank"] for record in records] == ["P1", "P2"]
    assert [record["equation"] for record in records] == [
        "b + a*cos(theta)",
        "b + a*exp(-0.5*(wrap(theta-m)/s)**2)",
    ]
    first, second = records
    assert first["recorded_mse"] == 2.8 and first["recorded_source"] == "recorded"
    assert first["refit_mse"] == 2.5 and first["grid_refit_mse"] == 2.5
    assert first["refit_source"] == "charts.json" and first["has_curves"]
    assert second["recorded_mse"] == 2.5 and second["refit_mse"] is None
    assert second["refit_source"] == "missing" and not second["has_curves"]
    assert second["confirmation_status"] == "no-confirmation-record"
    assert second["confirmation_mse"] is None and second["confirmation_outcome"] is None


def test_project_front_reuses_rows_already_in_legacy_order():
    wave = _wave()
    projected = project_front(wave, _charts(), pareto_front(fitted_rows(wave)))
    direct = front_records(wave, _charts())
    lanes = ("recorded_mse", "refit_mse", "confirmation_status")
    assert [{key: record[key] for key in lanes} for record in projected] == [
        {key: record[key] for key in lanes} for record in direct
    ]


def test_front_records_default_to_no_records_before_the_first_batch():
    assert front_records(_wave(), _charts(), step=0) == []
    assert front_records({}, _charts()) == []


def test_confirmation_is_shown_only_for_the_exact_frozen_shortlist_equation():
    wave = _wave() | {
        "shortlist": {"idea-1": {"equation": "b + a*cos(theta)"}},
        "confirmation": [{"node": "idea-1", "outcome": "confirmed_fit", "metrics": {"mse": 2.61}}],
        "claims": {"idea-1": "supported_fit"},
    }
    first, second = front_records(wave, _charts())
    assert first["shortlist_verified"] and first["confirmation_status"] == "recorded"
    assert first["confirmation_outcome"] == "confirmed_fit"
    assert first["confirmation_mse"] == 2.61 and first["confirmation_claim"] == "supported_fit"
    assert not second["shortlist_verified"]
    assert second["confirmation_status"] == "unverified-shortlist"
    assert second["confirmation_mse"] is None and second["confirmation_outcome"] is None
    assert second["confirmation_claim"] is None


def test_confirmation_without_a_shortlist_join_is_withheld():
    wave = _wave() | {
        "confirmation": [{"node": "idea-1", "outcome": "confirmed_fit", "metrics": {"mse": 2.61}}]
    }
    first = front_records(wave, _charts())[0]
    assert first["confirmation_status"] == "unverified-shortlist"
    assert first["confirmation_mse"] is None and first["confirmation_outcome"] is None


def test_selection_and_locked_results_are_never_a_confirmation_lane():
    wave = _wave() | {
        "selection": {"winner": "idea-1", "metrics": {"idea-1": {"mse": 1.1}}},
        "locked": {"idea-1": {"mse": 0.9}},
    }
    first = front_records(wave, _charts())[0]
    assert first["confirmation_status"] == "no-confirmation-record"
    assert first["confirmation_mse"] is None and first["confirmation_outcome"] is None


def test_manual_records_collapse_the_refit_lane_into_the_recorded_source():
    wave = _wave() | {"config": {"manual": True}}
    first = front_records(wave, _charts())[0]
    assert first["recorded_mse"] == 2.8 and first["recorded_source"] == "refit-source"
    assert first["refit_mse"] is None and first["grid_refit_mse"] == 2.5
    assert first["refit_source"] == "same-as-recorded"


def test_front_records_without_charts_name_the_missing_refit():
    records = front_records(_wave())
    assert records[0]["refit_mse"] is None and records[0]["grid_refit_mse"] is None
    assert records[0]["refit_source"] == "missing" and not records[0]["has_curves"]


def test_provenance_record_reports_missing_fields_explicitly():
    record = provenance_record({"episodes": []}, None)
    assert record["run_label"] is None and record["status"] is None
    assert record["fitter"] is None and record["starts"] is None and record["split"] is None
    assert record["snapshot"] is None and record["charts_present"] is False
    assert record["charts_stale"] is None and record["manual"] is False


def test_provenance_record_reads_config_and_compares_snapshot_ids():
    wave = _wave() | {
        "run_label": "wide-b",
        "status": "complete",
        "planned_batches": 40,
        "snapshot": "wave-snap-2",
        "config": {"fitter": "lm-bounded", "starts": 10, "split": "strict-holdout-v1"},
    }
    record = provenance_record(wave, {"snapshot": "charts-snap-1", "rows": []})
    assert record["run_label"] == "wide-b" and record["status"] == "complete"
    assert record["batch"] == 1 and record["planned_batches"] == 40
    assert record["fitter"] == "lm-bounded" and record["starts"] == 10
    assert record["split"] == "strict-holdout-v1"
    assert record["snapshot"] == "wave-snap-2" and record["charts_snapshot"] == "charts-snap-1"
    assert record["charts_present"] and record["charts_stale"] is True
    matching = provenance_record(wave, {"snapshot": "wave-snap-2", "rows": []})
    assert matching["charts_stale"] is False
