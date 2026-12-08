import openpyxl
import pandas as pd

from reporting.csv_exporter import export_csv
from reporting.excel_exporter import export_excel
from reporting.image_exporter import export_annotated
from test_database import sample


def test_exports(repo, model_id, tmp_path):
    sid, rid = sample(repo, model_id, tmp_path)
    repo.set_review(rid, "Incorrect", "=1+1")
    frame = pd.read_csv(export_csv(repo, sid, tmp_path / "r.csv"))
    assert len(frame) == 2
    first = export_excel(repo, sid, tmp_path / "r.xlsx")
    assert export_excel(repo, sid, tmp_path / "r.xlsx") != first
    book = openpyxl.load_workbook(first)
    assert book.sheetnames == ["Session Summary", "Image Results", "Detection Details",
                               "Performance Metrics", "Manual Review"]
    assert book["Manual Review"]["C2"].data_type == "s"
    written, problems = export_annotated(repo, sid, tmp_path / "out")
    assert written == 0 and "not found" in problems[0]
