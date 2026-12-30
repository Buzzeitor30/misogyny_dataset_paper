"""Build the tie-review workbooks: one identical .xlsx per expert, for Google Sheets.

Tab "Misoginia": verses tied on M/NM. Tab "Tipos": M verses with a tied type or stereotype,
where only the tied cells are open. Previous votes are not shown, to avoid biasing the experts.
Read the completed files back with scripts/resolve_ties.py.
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
DETAILS = {
    "type_sexualization": "Sexualización",
    "type_violence": "Violencia",
    "type_hate": "Odio",
    "type_not_related": "No relacionado",
    "has_gender_stereotype": "Estereotipo de género",
}
CONTEXT = ["Nº", "Artista", "Canción", "Verso nº", "Letra"]
CLOSED = "—"

HEADER = PatternFill("solid", fgColor="1F3864")
OPEN = PatternFill("solid", fgColor="FFF2CC")
GREY = PatternFill("solid", bgColor="D9D9D9", fgColor="D9D9D9")
GREEN = PatternFill("solid", bgColor="C6EFCE", fgColor="C6EFCE")

INSTRUCTIONS = [
    ("Desempate de anotaciones: hoja de revisión", "title"),
    ("Trabaja de forma independiente: no comentes tus respuestas con los demás expertos hasta que los tres hayáis terminado.", None),
    ("Juzga solo el verso que se muestra, no la canción completa.", None),
    ("Rellena únicamente las celdas amarillas. No borres filas ni cambies la columna verse_id.", None),
    ("", None),
    ("Pestaña «Misoginia»", "head"),
    ("1. Elige M (misógino) o NM (no misógino).", None),
    ("2. Si eliges NM, deja vacías las demás columnas.", None),
    ("3. Si eliges M, marca Sí en cada tipo presente (al menos uno; puede haber varios). Un tipo vacío cuenta como No.", None),
    ("4. Si eliges M, indica también Sí o No en Estereotipo de género.", None),
    ("", None),
    ("Pestaña «Tipos»", "head"),
    ("Estos versos ya están decididos como M. Responde Sí o No en cada celda amarilla; las celdas con — ya están resueltas.", None),
    ("", None),
    ("La columna Estado indica OK cuando la fila está completa.", None),
    ("", None),
    ("Definiciones", "head"),
    ("M: la letra expresa desprecio, hostilidad, menosprecio, cosificación o subordinación de las mujeres por razón de su género.", None),
    ("Sexualización: reduce a las mujeres a objetos sexuales o a su cuerpo, o las trata como disponibles para el consumo sexual.", None),
    ("Violencia: expresa, describe, incita o normaliza violencia física, psicológica o sexual contra las mujeres.", None),
    ("Odio: expresa odio, desprecio, insultos u hostilidad hacia las mujeres, como grupo o individualmente, por su género.", None),
    ("No relacionado: es misógino, pero no encaja en ninguno de los tres tipos anteriores.", None),
    ("Estereotipo de género: presenta a las mujeres mediante roles, rasgos o conductas rígidos o generalizados atribuidos a su género.", None),
    ("", None),
]


def text(cell, value):
    """Write as text, so that lyrics can never be read as a formula."""
    cell.value = value
    cell.data_type = "s"


def add_tab(book, name, verses, answers):
    sheet = book.create_sheet(name)
    headers = [*CONTEXT, *answers, "Estado", "Comentario (opcional)", "verse_id"]
    widths = [6, 20, 24, 9, 70, *[15] * len(answers), 20, 28, 18]
    for i, (header, width) in enumerate(zip(headers, widths), 1):
        cell = sheet.cell(1, i, header)
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEADER
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        sheet.column_dimensions[cell.column_letter].width = width
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "F2"
    for i, row in enumerate(verses.itertuples(), 2):
        sheet.cell(i, 1, i - 1)
        for j, value in ((2, row.artist_name), (3, row.song_title), (5, row.lyrics), (len(headers), row.verse_id)):
            text(sheet.cell(i, j), value)
        sheet.cell(i, 4, int(row.verse_number))
        for j in range(1, len(headers) + 1):
            sheet.cell(i, j).alignment = Alignment(
                wrap_text=True, vertical="top", horizontal="left" if j in (2, 3, 5) else "center")
        lines = sum(max(1, math.ceil(len(line) / 60)) for line in row.lyrics.split("\n"))
        sheet.row_dimensions[i].height = min(409, 16 * lines + 12)   # 409 is the format's maximum
    return sheet


def dropdown(sheet, ranges, options):
    rule = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True, showErrorMessage=True)
    for cells in ranges:
        rule.add(cells)
    sheet.add_data_validation(rule)


def build(ties, types):
    book = Workbook()
    intro = book.active
    intro.title = "Instrucciones"
    intro.column_dimensions["A"].width = 120
    for i, (line, style) in enumerate(INSTRUCTIONS, 1):
        cell = intro.cell(i, 1, line)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        if style:
            cell.font = Font(bold=True, size=16 if style == "title" else 12)

    sheet = add_tab(book, "Misoginia", ties, ["M / NM", *DETAILS.values()])
    last = len(ties) + 1
    for row in sheet[f"F2:K{last}"]:
        for cell in row:
            cell.fill = OPEN
    dropdown(sheet, [f"F2:F{last}"], ["M", "NM"])
    dropdown(sheet, [f"G2:K{last}"], ["Sí", "No"])
    for i in range(2, last + 1):
        sheet[f"L{i}"] = (f'=IF(F{i}="","Pendiente",IF(F{i}="NM",IF(COUNTA(G{i}:K{i})=0,"OK","Vacía los tipos"),'
                          f'IF(COUNTIF(G{i}:J{i},"Sí")=0,"Marca algún tipo",IF(K{i}="","Falta estereotipo","OK"))))')
    sheet.conditional_formatting.add(f"G2:K{last}", FormulaRule(formula=['$F2="NM"'], fill=GREY))
    sheet.conditional_formatting.add(f"L2:L{last}", FormulaRule(formula=['$L2="OK"'], fill=GREEN))

    sheet = add_tab(book, "Tipos", types, list(DETAILS.values()))
    last_types = len(types) + 1
    open_cells = []
    for i, row in enumerate(types.itertuples(), 2):
        for j, column in enumerate(DETAILS, 6):
            cell = sheet.cell(i, j)
            if getattr(row, column) == TIE:
                cell.fill = OPEN
                open_cells.append(cell.coordinate)
            else:
                cell.value, cell.fill = CLOSED, GREY
        sheet[f"K{i}"] = f'=IF(COUNTBLANK(F{i}:J{i})=0,"OK","Pendiente")'
    dropdown(sheet, open_cells, ["Sí", "No"])
    sheet.conditional_formatting.add(f"K2:K{last_types}", FormulaRule(formula=['$K2="OK"'], fill=GREEN))

    row = len(INSTRUCTIONS) + 1
    intro.cell(row, 1, "Progreso").font = Font(bold=True, size=12)
    intro.cell(row + 1, 1, f'="Misoginia: "&COUNTIF(Misoginia!L2:L{last},"OK")&" de {len(ties)}"')
    intro.cell(row + 2, 1, f'="Tipos: "&COUNTIF(Tipos!K2:K{last_types},"OK")&" de {len(types)}"')
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data/2027/etiquetas_finales_v2.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/2027/desempate"))
    parser.add_argument("--experts", type=int, default=3)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ties = labels[labels["is_misogynistic"].eq(TIE)]
    types = labels[labels["is_misogynistic"].eq("M") & labels[list(DETAILS)].eq(TIE).any(axis=1)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.out_dir / f"desempate_experto_{i}.xlsx" for i in range(1, args.experts + 1)]
    existing = [p.name for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite, they may hold answers: {existing}")
    for path in paths:
        build(ties, types).save(path)
    print(f"{len(paths)} workbooks in {args.out_dir}: {len(ties)} M/NM ties, {len(types)} verses with tied types")


if __name__ == "__main__":
    main()
