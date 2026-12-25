from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def page_runner(name):
    import streamlit_app

    getattr(streamlit_app, name)()


@pytest.mark.parametrize("name", ["overview", "churn_evaluation", "churn_scoring", "segments", "retention", "limitations"])
def test_page_loads(name):
    app = AppTest.from_function(page_runner, args=(name,), default_timeout=120).run()
    assert not app.exception
    assert not app.error
    assert not any("missing" in note.value.lower() for note in app.warning)
    if name == "segments":
        assert len(app.echarts_chart) == 1
        assert app.dataframe[0].value["Customers"].sum() == 4338
    if name == "retention":
        assert len(app.dataframe) == 3


def test_sample_batch_scoring():
    app = AppTest.from_function(page_runner, args=("churn_scoring",), default_timeout=30).run()
    sample = (Path(__file__).resolve().parents[1] / "app_assets" / "sample_churn_input.csv").read_bytes()
    app.file_uploader[0].upload("sample_churn_input.csv", sample)
    app.run()
    assert not app.exception
    assert app.success
    assert len(app.dataframe[0].value) == 3
    app.button[0].click().run(timeout=120)
    assert not app.exception
    assert len(app.dataframe) == 2
    assert len(app.dataframe[1].value) == 19


def test_invalid_batch_reports_error():
    app = AppTest.from_function(page_runner, args=("churn_scoring",), default_timeout=30).run()
    app.file_uploader[0].upload("bad.csv", b"MonthlyCharges\n20\n")
    app.run()
    assert not app.exception
    assert app.error
