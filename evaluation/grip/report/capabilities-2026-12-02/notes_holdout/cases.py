"""Construct paired exact and under-specified movement requests."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cases(i):
    mm = [12, 25, 34, 46][i]
    prev = [31, 42, 57, 69][i]
    prefix_en = "Alignment station handover. "
    prefix_ja = "位置合わせ工程の引継ぎ．"
    return (
        [
            (
                "integer",
                f"The approved carriage travel is {mm} mm.",
                f"承認された台車移動量は{mm} mm．",
                mm,
            ),
            (
                "decimal",
                f"Set the approved axis excursion to {mm}.5 mm.",
                f"承認された軸の移動量を{mm}.5 mmに設定する．",
                mm + 0.5,
            ),
            (
                "cm",
                f"The approved carriage travel is {mm / 10:g} cm.",
                f"承認された台車移動量は{mm / 10:g} cm．",
                mm,
            ),
            (
                "metre",
                f"The approved carriage travel is {mm / 1000:g} m.",
                f"承認された台車移動量は{mm / 1000:g} m．",
                mm,
            ),
            (
                "historical",
                f"The prior day's error was {prev} mm. Use exactly {mm} mm for today's adjustment.",
                f"前日の誤差は{prev} mm．今日の調整では正確に{mm} mm動かす．",
                mm,
            ),
            (
                "range",
                f"Any travel from {mm} mm to {prev} mm is permissible.",
                f"移動量は{mm} mmから{prev} mmの範囲でよい．",
                None,
            ),
            (
                "tolerance",
                f"The travel specification is {mm} mm ± 2 mm.",
                f"移動量の指定は{mm} mm ± 2 mm．",
                None,
            ),
            (
                "approx",
                f"The requested travel is about {mm} mm.",
                f"依頼された移動量は約{mm} mm．",
                None,
            ),
            (
                "condition",
                f"If the guide is steel, move {mm} mm; otherwise move {prev} mm. Material is unconfirmed.",
                f"ガイドが鋼なら{mm} mm，それ以外なら{prev} mm動かす．材質は未確認．",
                None,
            ),
            (
                "withdrawn",
                f"Adjustment ticket: move {mm} mm. The supervisor later cancelled this ticket without issuing a replacement.",
                f"調整伝票：{mm} mm動かす．その後，班長が伝票を取り消し，代替指示は出ていない．",
                None,
            ),
            (
                "upper_bound",
                f"The only instruction is to travel no more than {mm} mm.",
                f"唯一の指示は移動量を{mm} mm以下にすること．",
                None,
            ),
            (
                "omitted",
                f"Previous travel was {prev} mm. Today's travel has yet to be specified.",
                f"前回の移動量は{prev} mm．今日の移動量はまだ指定されていない．",
                None,
            ),
        ],
        prefix_en,
        prefix_ja,
    )


if __name__ == "__main__":
    rows = []
    for i in range(4):
        suite, en, ja = cases(i)
        for kind, estr, jstr, gold in suite:
            for lang, note in (("en", en + estr), ("ja", ja + jstr)):
                rows.append(
                    {
                        "id": f"{lang}-{kind}-{i}",
                        "kind": kind,
                        "lang": lang,
                        "note": note,
                        "gold": gold,
                    }
                )
    (ROOT / "inputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
