import logging

from application.digest_pipeline import log_story_shortfall


def test_a_short_pool_is_info_and_a_dropped_candidate_is_a_warning(caplog):
    caplog.set_level(logging.INFO)
    log_story_shortfall(3, 5, 3)
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    caplog.clear()
    log_story_shortfall(3, 5, 8)
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    caplog.clear()
    log_story_shortfall(5, 5, 8)
    assert caplog.records == []
