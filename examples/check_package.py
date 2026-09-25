"""Check the bundled toy TaskPackage without network or model calls."""
from pathlib import Path
from prompt2skill.taskpkg import TaskPackage

package = TaskPackage(Path(__file__).parent / "tiny_qa")
ok, report = package.calibrate()
assert ok, report
split = package.split_ids()
assert not set(split["train"]) & set(split["val"])
print(report)
