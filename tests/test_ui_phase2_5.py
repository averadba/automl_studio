"""AppTest workflow for Phases 2-5 pages (local store, synthetic data)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    return at


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


def _seg(at, label):
    return next(s for s in at.segmented_control if s.label == label)


@pytest.fixture(scope="module")
def at():
    at = AppTest.from_file(APP, default_timeout=120)
    _ok(at.run())
    at.selectbox(key="home_demo").select("customer_churn")
    _ok(_btn(at, "Create demo project").click().run())
    _ok(at.switch_page("app_pages/experiment_config.py").run())
    _seg(at, "Experiment mode").set_value("quick")
    _ok(at.run())
    _ok(_btn(at, "Save configuration").click().run())
    _ok(at.switch_page("app_pages/model_training.py").run())
    _btn(at, "Start training").click()
    _ok(at.run(timeout=600))
    assert at.session_state["experiment"] is not None
    return at


def test_class_imbalance(at):
    _ok(at.switch_page("app_pages/class_imbalance.py").run())
    _ok(_btn(at, "Run comparison").click().run(timeout=600))
    assert at.session_state["imb_compare"] is not None


def test_tuning(at):
    _ok(at.switch_page("app_pages/hyperparameter_tuning.py").run())
    next(n for n in at.number_input if n.label == "Trials").set_value(3)
    _ok(at.run())
    _ok(_btn(at, "Start tuning").click().run(timeout=600))
    assert at.session_state["tune_result"].run.status == "COMPLETED"


def test_threshold_and_calibration(at):
    _ok(at.switch_page("app_pages/threshold_optimization.py").run())
    for v in ["Metrics vs threshold", "Distribution", "Population impact", "Cost curve", "Confusion matrix"]:
        _ok(_seg(at, "Chart").set_value(v).run())
    at.slider[-1].set_value(0.3)
    _ok(at.run())
    _ok(_btn(at, "Save threshold with this model").click().run())
    exp = at.session_state["experiment"]
    assert exp.get_run(exp.best_run_id).threshold == pytest.approx(0.3)
    _ok(at.switch_page("app_pages/model_calibration.py").run())
    _ok(_btn(at, "Calibrate").click().run(timeout=600))
    assert any(getattr(r, "calibration", None) for r in at.session_state["experiment"].runs)


def test_explainability_and_whatif(at):
    _ok(at.switch_page("app_pages/model_explainability.py").run())
    next(s for s in at.slider if s.label.startswith("Rows explained")).set_value(50)
    _ok(at.run(timeout=300))
    for v in ["Permutation & native", "Partial dependence / ICE", "Local explanation", "Global (SHAP)"]:
        _ok(_seg(at, "View").set_value(v).run(timeout=300))
    _ok(at.switch_page("app_pages/what_if.py").run())


def test_registry_validation_batch_monitoring_reports(at, tmp_path):
    from data.synthetic import customer_churn

    _ok(at.switch_page("app_pages/model_registry.py").run())
    _ok(at.form_submit_button[0].click().run(timeout=300))
    assert any("Registered" in s.value for s in at.success)
    _ok(at.switch_page("app_pages/model_validation.py").run())
    _ok(at.switch_page("app_pages/batch_predictions.py").run())
    data = customer_churn(n=300, seed=101).drop(columns="churned").to_csv(index=False).encode()
    at.file_uploader[0].upload("new_customers.csv", data)
    _ok(at.run())
    _ok(_btn(at, "Generate predictions").click().run(timeout=300))
    assert at.session_state["bp_out"]["summary"]["n"] == 300
    _ok(at.switch_page("app_pages/model_monitoring.py").run())
    _ok(_btn(at, "Run monitoring").click().run(timeout=300))
    assert at.session_state["monitor_report"] is not None
    _ok(at.switch_page("app_pages/report_generator.py").run())
    for kind in ["executive", "technical"]:
        _ok(_seg(at, "Report type").set_value(kind).run())
        _ok(_btn(at, "Build report").click().run(timeout=300))
        assert at.session_state["report"] is not None
    for page in ["ai_assistant", "home", "experiment_history", "project_workspace", "settings", "model_leaderboard"]:
        _ok(at.switch_page(f"app_pages/{page}.py").run())
