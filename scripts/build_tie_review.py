"""Build the tie-review workbooks: one identical .xlsx per expert, for Google Sheets.

A single tab with one row per verse: song and artist, the verse, and the labelling columns.
Yellow cells are to be filled in; grey cells are already decided. First come the verses tied on
M/NM, then the M verses with a tied type or stereotype. Previous votes are not shown, to avoid
biasing the experts. Read the completed files back with scripts/resolve_ties.py.
"""

import argparse
import math
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

TIE = "EMPATE"
MAIN = "M / NM"
DETAILS = {
    "type_sexualization": "Sexualización",
    "type_violence": "Violencia",
    "type_hate": "Odio",
    "type_not_related": "No relacionado",
    "has_gender_stereotype": "Estereotipo de género",
}
HEADERS = ["Canción y artista", "Verso", MAIN, *DETAILS.values(), "verse_id"]
WIDTHS = [30, 70, 10, *[15] * len(DETAILS), 16]
CLOSED = "—"

HEADER = PatternFill("solid", fgColor="1F3864")
OPEN = PatternFill("solid", fgColor="FFF2CC")
GREY = PatternFill("solid", bgColor="D9D9D9", fgColor="D9D9D9")


def to_review(labels):
    """Verses with any tie: those tied on M/NM first, then those with only tied details."""
    ties = labels[labels["is_misogynistic"].eq(TIE)]
    details = labels[labels["is_misogynistic"].eq("M") & labels[list(DETAILS)].eq(TIE).any(axis=1)]
    return ties, details


def build(ties, details):
    book = Workbook()
    sheet = book.active
    sheet.title = "Desempate"
    for i, (header, width) in enumerate(zip(HEADERS, WIDTHS), 1):
        cell = sheet.cell(1, i, header)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEADER
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        sheet.column_dimensions[cell.column_letter].width = width
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "C2"

    main_rule = DataValidation(type="list", formula1='"M,NM"', allow_blank=True, showErrorMessage=True)
    detail_rule = DataValidation(type="list", formula1='"Sí,No"', allow_blank=True, showErrorMessage=True)
    sheet.add_data_validation(main_rule)
    sheet.add_data_validation(detail_rule)

    for i, row in enumerate(pd.concat([ties, details]).itertuples(), 2):
        for j, value in ((1, f"{row.song_title}\n{row.artist_name}"), (2, row.lyrics), (len(HEADERS), row.verse_id)):
            cell = sheet.cell(i, j, value)
            cell.data_type = "s"   # always text, so lyrics can never be read as a formula
        for j, column in enumerate(["is_misogynistic", *DETAILS], 3):
            cell, tied = sheet.cell(i, j), row.is_misogynistic == TIE
            if tied or getattr(row, column) == TIE:
                cell.fill = OPEN
                (main_rule if j == 3 else detail_rule).add(cell)
            else:
                cell.value, cell.fill = "M" if j == 3 else CLOSED, GREY
        for j in range(1, len(HEADERS) + 1):
            sheet.cell(i, j).alignment = Alignment(
                wrap_text=True, vertical="top", horizontal="left" if j <= 2 else "center")
        lines = sum(max(1, math.ceil(len(line) / 60)) for line in row.lyrics.split("\n"))
        sheet.row_dimensions[i].height = min(409, max(44, 16 * lines + 12))   # 409 is the format's maximum

    # Choosing NM greys out the details, which must then stay empty.
    sheet.conditional_formatting.add(f"D2:H{sheet.max_row}", FormulaRule(formula=['$C2="NM"'], fill=GREY))
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data/2027/etiquetas_finales_v2.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/2027/desempate"))
    parser.add_argument("--experts", type=int, default=3)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ties, details = to_review(labels)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.out_dir / f"desempate_experto_{i}.xlsx" for i in range(1, args.experts + 1)]
    existing = [p.name for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite, they may hold answers: {existing}")
    for path in paths:
        build(ties, details).save(path)
    print(f"{len(paths)} workbooks in {args.out_dir}: {len(ties)} M/NM ties + {len(details)} verses with tied details")


if __name__ == "__main__":
    main()
