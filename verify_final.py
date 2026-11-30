"""Verify archived results and notebooks without training or rewriting experiments."""

from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import audit_cuda
from cwru import ROOT
from experiment import digest
import fault_only
import fault_only_report
import preprocess
from validate_cnns import check_aggregation
from validate_experiment import ExperimentChecks
from validate_fault_only import FaultOnlyChecks


def snapshot():
    directories = (preprocess.OUTPUT, ROOT / "data/raw", ROOT / "results/runs")
    return {path.relative_to(ROOT).as_posix(): digest(path) for folder in directories
            for path in folder.rglob("*") if path.is_file()}


def audit_archives():
    def check_archive(path, contents):
        assert json.loads(path.read_text(encoding="utf-8")) == contents, path
        if path.name == "audit.json":
            print(f"Audit receipt matched for {path.parent.parent.name}.")

    with patch.object(audit_cuda, "write_json", check_archive):
        audit_cuda.audit(fault_only.PRIMARY)
    with patch.object(fault_only_report, "write_json", check_archive):
        fault_only_report.audit()

    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        load = partial(preprocess.load_partition, output=scratch)
        with patch.object(preprocess, "OUTPUT", scratch), patch.object(preprocess, "load_partition", load):
            preprocess.run()
        assert all(digest(path) == digest(preprocess.OUTPUT / path.name) for path in scratch.iterdir())
        print("Scratch preprocessing reproduced all six archived processed files byte for byte.")

    with patch.object(fault_only, "write_json", side_effect=AssertionError("Unexpected write")):
        fault_only.prepare()


def test_without_fitting():
    check_aggregation()
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case) for case in (FaultOnlyChecks, ExperimentChecks))
    # Exercise refit ordering, serialization and evaluation with no optimizer step.
    with patch("experiment.train_epoch", return_value=0.0) as epoch:
        assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
        epoch.assert_called_once()
    print("Synthetic refit used a stubbed epoch. CNN optimization and smoke-training paths were omitted.")


def validate_notebooks():
    import nbformat
    from nbclient import NotebookClient

    directory = ROOT / "notebooks"
    for path in sorted(directory.glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            compile(cell.source, cell.id, "exec")
            if path.name.startswith("02"):
                cell.source = cell.source.replace("run()", "assert (OUTPUT / 'normalization.json').is_file()")
            if path.name.startswith("05"):
                cell.source = cell.source.replace(
                    "tables, figures = generate(run_directory)",
                    "from unittest.mock import patch\n"
                    "with patch('pandas.DataFrame.to_csv'), patch('matplotlib.figure.Figure.savefig'):\n"
                    "    tables, figures = generate(run_directory)",
                )
        notebook.cells = [cell for cell in notebook.cells if cell.id != "inner-smoke-run"]
        NotebookClient(notebook, timeout=180, resources={"metadata": {"path": str(directory)}}).execute()
        print(f"{path.name} passed notebook review.", flush=True)


if __name__ == "__main__":
    before = snapshot()
    try:
        test_without_fitting()
        audit_archives()
        validate_notebooks()
    finally:
        after = snapshot()
        changed = [name for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)]
        assert not changed, f"Archive changes: {changed}"
        print(f"Verified {len(after):,} source-data, processed-data and run files unchanged by SHA-256.", flush=True)
