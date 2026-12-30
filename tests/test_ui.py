"""UI workflow tests with Streamlit AppTest (in-process, local metadata store)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ALL_PAGES = sorted(p.as_posix().split("/")[-1] for p in (Path(APP).parent / "app_pages").glob("*.py"))


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    return at


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


@pytest.fixture(scope="module")
def trained():
    """Run the full workflow once: demo project -> profiling -> preparation -> config -> training."""
    at = AppTest.from_file(APP, default_timeout=60)
    _ok(at.run())
    at.selectbox(key="home_demo").select("customer_churn")
    _ok(_btn(at, "Create demo project").click().run())
    assert at.session_state["dataset_df"] is not None
    _ok(at.switch_page("app_pages/data_preparation.py").run())
    _ok(_btn(at, "Save preparation").click().run())
    _ok(at.switch_page("app_pages/experiment_config.py").run())
    next(s for s in at.segmented_control if s.label == "Experiment mode").set_value("quick")
    _ok(at.run())
    _ok(_btn(at, "Save configuration").click().run())
    assert at.session_state["exp_config"] is not None
    _ok(at.switch_page("app_pages/model_training.py").run())
    _btn(at, "Start training").click()
    _ok(at.run(timeout=600))
    assert at.session_state["experiment"] is not None
    return at


@pytest.mark.parametrize("page", ALL_PAGES)
def test_every_page_renders_without_project(page):
    at = AppTest.from_file(APP, default_timeout=60)
    _ok(at.run())
    _ok(at.switch_page(f"app_pages/{page}").run())


def test_training_results(trained):
    exp = trained.session_state["experiment"]
    assert exp.status == "COMPLETED"
    statuses = {r.algorithm: r.status for r in exp.runs}
    assert statuses["dummy_clf"] == "COMPLETED"
    assert any(df.value is not None for df in trained.dataframe)


@pytest.mark.parametrize("page", ["data_profiling", "data_import", "model_leaderboard", "experiment_history",
                                  "project_workspace", "home", "settings"])
def test_pages_with_context(trained, page):
    _ok(trained.switch_page(f"app_pages/{page}.py").run())


def test_profiling_views(trained):
    at = trained
    _ok(at.switch_page("app_pages/data_profiling.py").run())
    view = next(s for s in at.segmented_control if s.label == "View")
    for option in ["Issues", "Numeric", "Categorical", "Missing values", "Correlations", "Distributions", "Target analysis"]:
        view = next(s for s in at.segmented_control if s.label == "View")
        _ok(view.set_value(option).run())


def test_evaluation_views(trained):
    at = trained
    _ok(at.switch_page("app_pages/model_evaluation.py").run())
    for part in ["Validation (out-of-fold)", "Training", "Final test"]:
        _ok(next(s for s in at.segmented_control if s.label == "Partition").set_value(part).run())
    for option in ["Confusion matrix", "ROC", "Precision-recall", "Gains & lift", "Probabilities", "Calibration",
                   "Threshold", "Report", "Learning curve"]:
        _ok(next(s for s in at.segmented_control if s.label == "Chart").set_value(option).run())
    _ok(_btn(at, "Compute learning curve").click().run(timeout=300))
    _ok(at.toggle[-1].set_value(True).run())


def test_history_reload(trained):
    at = trained
    _ok(at.switch_page("app_pages/experiment_history.py").run())
    _ok(_btn(at, "Load into workspace").click().run())
    assert at.session_state["experiment"] is not None
