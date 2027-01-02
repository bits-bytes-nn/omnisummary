from domain.models import HealthReport, SourceHealth, SourceStatus


def _named(report: HealthReport, status: SourceStatus) -> list[str]:
    return [s.name for s in report.sources if s.status == status]


class TestHealthReport:
    def test_empty_report_has_no_failures(self):
        assert _named(HealthReport(), SourceStatus.FAILED) == []

    def test_failed_sources_names_only_the_failed_source(self):
        report = HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=10, status=SourceStatus.OK),
                SourceHealth(name="youtube", item_count=0, status=SourceStatus.FAILED, detail="403"),
            ]
        )
        assert _named(report, SourceStatus.FAILED) == ["youtube"]

    def test_empty_source_is_not_a_failure(self):
        report = HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=10, status=SourceStatus.OK),
                SourceHealth(name="youtube", item_count=0, status=SourceStatus.EMPTY),
            ]
        )
        assert _named(report, SourceStatus.FAILED) == []

    def test_summary_includes_all_sources(self):
        report = HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=12, status=SourceStatus.OK),
                SourceHealth(name="youtube", item_count=0, status=SourceStatus.FAILED, detail="boom"),
            ]
        )
        summary = report.summary()
        assert "[OK] rss: 12 items" in summary
        assert "[FAILED] youtube: 0 items — boom" in summary

    def test_summary_omits_detail_when_absent(self):
        report = HealthReport(sources=[SourceHealth(name="rss", item_count=3, status=SourceStatus.OK)])
        assert report.summary() == "[OK] rss: 3 items"

    def test_stale_is_reported_but_is_not_a_failure(self):
        # A STALE source produced items off a park file whose sync has stopped: it must be listed
        # for alerting, but must NOT land in failed_sources (which drives the FAILED escalation).
        report = HealthReport(
            sources=[
                SourceHealth(name="rss", item_count=10, status=SourceStatus.OK),
                SourceHealth(name="youtube", item_count=3, status=SourceStatus.STALE, detail="72.0h old"),
            ]
        )
        assert _named(report, SourceStatus.FAILED) == []
        assert _named(report, SourceStatus.STALE) == ["youtube"]
        assert "[STALE] youtube: 3 items — 72.0h old" in report.summary()

    def test_stale_sources_empty_when_all_healthy(self):
        report = HealthReport(sources=[SourceHealth(name="rss", item_count=1, status=SourceStatus.OK)])
        assert _named(report, SourceStatus.STALE) == []
