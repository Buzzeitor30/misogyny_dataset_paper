"""Settle the ties of etiquetas_finales_v2.csv with the experts' completed workbooks.

Rules (three experts, one vote each):
  - Tied M/NM: the experts' majority.
  - If that gives M, each type and the stereotype: majority of the experts who chose M. If only
    two chose M and they disagree, the verse's three original M votes are added (5 votes, no tie).
  - Tied type or stereotype on a verse already M: the experts' majority.
Labels that were not tied never change. Stops without writing anything if an answer is missing.
"""

import argparse
from pathlib import Path

import pandas as pd

from build_tie_review import CLOSED, DETAILS, TIE

POSITIVE = {c: ("Y", "N") if c == "has_gender_stereotype" else ("True", "False") for c in DETAILS}


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def read_expert(path, labels):
    """Return ({verse_id: "M"/"NM"}, {(verse_id, column): bool}, problems) for one workbook."""
    main, details, problems = {}, {}, []
    tied = labels["is_misogynistic"].eq(TIE)
    expected = {"Misoginia": labels[tied],
                "Tipos": labels[labels["is_misogynistic"].eq("M") & labels[list(DETAILS)].eq(TIE).any(axis=1)]}
    for tab, verses in expected.items():
        sheet = pd.read_excel(path, sheet_name=tab, dtype=str, keep_default_na=False)
        sheet = sheet.apply(lambda s: s.str.strip())
        sheet = sheet[sheet["verse_id"].ne("")]
        if sheet["verse_id"].duplicated().any() or set(sheet["verse_id"]) != set(verses["verse_id"]):
            problems.append(f"{path.name} [{tab}]: rows were added, removed or duplicated")
            continue
        sheet = sheet.set_index("verse_id")
        for verse in verses.itertuples():
            row, where = sheet.loc[verse.verse_id], f"{path.name} [{tab}] {verse.verse_id}"
            answers = {c: row[name] for c, name in DETAILS.items()}
            if any(a not in ("Sí", "No", "", CLOSED) for a in answers.values()):
                problems.append(f"{where}: unexpected value")
            elif tab == "Tipos":
                for c in DETAILS:
                    if getattr(verse, c) == TIE:
                        if answers[c] not in ("Sí", "No"):
                            problems.append(f"{where}: {c} is empty")
                        details[verse.verse_id, c] = answers[c] == "Sí"
            elif row["M / NM"] == "NM":
                main[verse.verse_id] = "NM"
                if any(answers.values()):
                    problems.append(f"{where}: NM with types filled in")
            elif row["M / NM"] == "M":
                main[verse.verse_id] = "M"
                types = [c for c in DETAILS if c != "has_gender_stereotype"]
                if not any(answers[c] == "Sí" for c in types) or answers["has_gender_stereotype"] == "":
                    problems.append(f"{where}: M without a type or without stereotype")
                details |= {(verse.verse_id, c): answers[c] == "Sí" for c in DETAILS}
            else:
                problems.append(f"{where}: M / NM is empty")
    return main, details, problems


def original_m_votes(data, verse_ids):
    """Votes for M behind v2 (human plus pseudo-label), as {verse_id: rows}."""
    human = read_csv(data / "etiquetas_unidas.csv")
    pseudo = read_csv(data / "pseudoetiquetas_claude.csv")
    votes = pd.concat([human, pseudo]).drop_duplicates(["user_username", "verse_id"])   # human first
    votes = votes[votes["verse_id"].isin(verse_ids) & votes["is_misogynistic"].eq("M")]
    return dict(tuple(votes.groupby("verse_id")))


def alpha(units):
    """Krippendorff's nominal alpha for lists of booleans, one list per item."""
    units = [u for u in units if len(u) >= 2]
    n, k = sum(map(len, units)), sum(map(sum, units))
    observed = sum(2 * sum(u) * (len(u) - sum(u)) / (len(u) - 1) for u in units)
    expected = 2 * k * (n - k) / (n - 1) if n > 1 else 0
    return len(units), 1 - observed / expected if expected else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/2027"))
    parser.add_argument("--reviews", type=Path, default=Path("data/2027/desempate"),
                        help="folder with the three completed .xlsx files")
    args = parser.parse_args()

    labels = read_csv(args.data / "etiquetas_finales_v2.csv")
    paths = sorted(args.reviews.glob("desempate_experto_*.xlsx"))
    if len(paths) != 3:
        raise SystemExit(f"Expected 3 workbooks in {args.reviews}, found {len(paths)}")
    experts = [read_expert(path, labels) for path in paths]
    problems = [p for e in experts for p in e[2]]
    if problems:
        raise SystemExit("\n".join(problems[:20]) + f"\n{len(problems)} problem(s) to fix; nothing was written")

    tied = labels.loc[labels["is_misogynistic"].eq(TIE), "verse_id"]
    original = original_m_votes(args.data, set(tied))
    final = labels.set_index("verse_id")
    final["desempate_expertos"] = (final[["is_misogynistic", *DETAILS]] == TIE).any(axis=1).astype(int)
    pooled = 0
    for verse in tied:
        says_m = [e for e in experts if e[0][verse] == "M"]
        final.loc[verse, "is_misogynistic"] = "M" if len(says_m) >= 2 else "NM"
        for c, (positive, negative) in POSITIVE.items():
            if len(says_m) < 2:
                final.loc[verse, c] = ""
                continue
            votes = [e[1][verse, c] for e in says_m]
            if 2 * sum(votes) == len(votes):
                votes += original[verse][c].eq(positive).tolist()
                pooled += 1
            assert 2 * sum(votes) != len(votes)
            final.loc[verse, c] = positive if 2 * sum(votes) > len(votes) else negative
    was_m = labels.set_index("verse_id")["is_misogynistic"].eq("M")
    for c, (positive, negative) in POSITIVE.items():
        for verse in final.index[was_m & final[c].eq(TIE)]:
            final.loc[verse, c] = positive if sum(e[1][verse, c] for e in experts) >= 2 else negative
    assert not final[["is_misogynistic", *DETAILS]].eq(TIE).any(axis=None)

    final = final.reset_index()[[*labels.columns, "desempate_expertos"]]
    final.to_csv(args.data / "etiquetas_finales_v2_resueltas.csv", index=False, encoding="utf-8-sig")

    rows = [("M/NM", "is_misogynistic", *alpha([[e[0][v] == "M" for e in experts] for v in tied]))]
    type_ties = {c: labels.loc[labels["is_misogynistic"].eq("M") & labels[c].eq(TIE), "verse_id"] for c in DETAILS}
    for c in DETAILS:
        rows.append(("M/NM ties, M votes", c, *alpha([[e[1][v, c] for e in experts if e[0][v] == "M"] for v in tied])))
        rows.append(("type ties", c, *alpha([[e[1][v, c] for e in experts] for v in type_ties[c]])))
    agreement = pd.DataFrame(rows, columns=["conjunto", "etiqueta", "n_versos", "krippendorff_alpha"]).round(4)
    agreement.to_csv(args.data / "concordancia_expertos.csv", index=False, encoding="utf-8-sig")

    print(final["is_misogynistic"].value_counts().to_string())
    print(f"\n{pooled} type label(s) needed the original votes to break a 1-1 split\n")
    print(agreement.to_string(index=False))


if __name__ == "__main__":
    main()
