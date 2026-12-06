"""`--capture-baseline` must fail, not pass, when the run had nothing to capture."""

from benchmarks import cli


class _Bench:
    name = "fake"

    def __init__(self, path):
        self._path = path
        self.reported = None

    def capture_baseline(self, results, provider_name):
        return self._path

    def compare(self, results, provider_name):  # pragma: no cover - not used when capturing
        raise AssertionError("compare() must not run when capturing")

    def generate_report(self, results, provider_name, formats, regressions):
        self.reported = regressions


def test_capture_with_no_usable_data_is_a_regression():
    bench = _Bench(path=None)
    regs = cli._finish_one(bench, {"summary": {"n_files": 0}}, "p", ("json",), capture=True, check=True)
    assert len(regs) == 1 and "no baseline captured" in regs[0]
    assert bench.reported == regs


def test_capture_with_data_is_clean(tmp_path):
    bench = _Bench(path=tmp_path / "b.json")
    regs = cli._finish_one(bench, {"summary": {"n_files": 3}}, "p", ("json",), capture=True, check=True)
    assert regs == []
