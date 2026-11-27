"""Turn a pytest JUnit XML file into docs/test_report.md (test case / expected / actual / status).

Only executed tests appear; skipped tests are listed as "not performed" with pytest's reason.
"""

from __future__ import annotations

import datetime as dt
import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CATEGORY = {"unit": "Unit (code correctness, fixtures)", "torch_code": "PyTorch code path (random weights)",
            "integration": "Integration (real OCT2017 outputs)"}


def _expected(name: str) -> str:
    text = name.split("[")[0].removeprefix("test_").replace("_", " ")
    params = name[len(name.split("[")[0]):]
    return text + (f" {params}" if params else "")


def build_test_report(junit_xml: str | Path, out_md: str | Path, environment_note: str = "") -> Path:
    root = ET.parse(junit_xml).getroot()
    rows, counts = [], {"passed": 0, "failed": 0, "error": 0, "not performed": 0}
    for case in root.iter("testcase"):
        classname = case.get("classname", "")
        where = f"{classname} {case.get('name', '')}"
        category = next((v for k, v in CATEGORY.items() if f"tests.{k}." in where), "other")
        if not classname:  # whole module skipped at collection (e.g. PyTorch not installed)
            classname, case.attrib["name"] = case.get("name", ""), "(all tests in module)"
        status, actual = "passed", "as expected"
        for tag, label in (("failure", "failed"), ("error", "error"), ("skipped", "not performed")):
            el = case.find(tag)
            if el is not None:
                status = label
                actual = (el.get("message") or el.text or "").strip().splitlines()[0][:150] if (el.get("message") or el.text) else label
                break
        counts[status] += 1
        rows.append((category, classname.split(".")[-1], case.get("name"), _expected(case.get("name")), actual, status))
    lines = [
        "# Test report", "",
        f"Generated {dt.datetime.now().isoformat(timespec='seconds')} from `{Path(junit_xml).name}`.",
        f"Python {sys.version.split()[0]} on {platform.platform()}. {environment_note}".strip(), "",
        f"**Summary:** {counts['passed']} passed, {counts['failed']} failed, {counts['error']} errors, "
        f"{counts['not performed']} not performed (skipped).", "",
        "Unit and PyTorch code-path tests verify the implementation with small fixtures; they are not model "
        "experiments and their inputs are never reported as results.", "",
        "| Category | Module | Test case | Expected result | Actual result | Status |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(out_md)


if __name__ == "__main__":
    build_test_report(sys.argv[1], sys.argv[2], " ".join(sys.argv[3:]))
