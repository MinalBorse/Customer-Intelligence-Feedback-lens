"""Build a complete, offline pipeline run in a temporary folder once per test session."""

import pytest

from feedback_lens.config import settings


@pytest.fixture(scope="session", autouse=True)
def pipeline_data(tmp_path_factory):
    settings.data_dir = tmp_path_factory.mktemp("lens-data")
    from feedback_lens.data.generate_feedback import generate, write
    from feedback_lens.pipeline.classify import load_reference_labels
    from feedback_lens.pipeline.clean import run_clean
    from feedback_lens.pipeline.embed import run_embed
    from feedback_lens.pipeline.themes import run_themes
    from feedback_lens.pipeline.trends import run_trends

    write(*generate())
    run_clean()
    load_reference_labels()
    run_embed(method="tfidf")
    run_themes(use_llm=False)
    run_trends()
    return settings.data_dir
