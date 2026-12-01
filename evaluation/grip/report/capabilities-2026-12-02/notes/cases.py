"""Construct paired operator notes with disjoint current and archived field values."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = {
    "part": {
        "type": "text",
        "instructions": "Which part ID is currently approved for this move? If the current part is unspecified, report missing.",
    },
    "distance": {
        "type": "number",
        "unit": "mm",
        "instructions": "What travel distance in millimeters is currently approved for this move? If unspecified, report missing.",
    },
    "day": {
        "type": "date",
        "instructions": "On what date is this move currently scheduled for execution? If unspecified, report missing.",
    },
}


def notes(i):
    part = ["PX-42", "JM-31", "KT-78", "BN-29"][i]
    old = ["VC-16", "LK-85", "HW-53", "QR-67"][i]
    dist, prev = (14, 38, 26, 52)[i], (43, 17, 59, 32)[i]
    day, earlier = f"2027-03-{10 + 2 * i:02}", f"2027-03-{11 + 2 * i:02}"
    en = f"Move {part} by {dist} mm on {day}."
    ja = f"{day}に{part}を{dist} mm移動する．"
    en_old = f"Move {old} by {prev} mm on {earlier}."
    ja_old = f"{earlier}に{old}を{prev} mm移動する．"
    current = {"part": part, "distance": dist, "day": day}
    absent = dict.fromkeys(current)
    tasks = [
        (
            "explicit",
            f"Shift handover. Approved job: {en}",
            f"交代引継ぎ．承認済みの作業は次の通り．{ja}",
            current,
        ),
        (
            "archive_after",
            f"Current ticket: {en} Archive only: {en_old}",
            f"今回の指示：{ja} 過去の記録：{ja_old}",
            current,
        ),
        (
            "archive_before",
            f"Archive only: {en_old} Current ticket: {en}",
            f"過去の記録：{ja_old} 今回の指示：{ja}",
            current,
        ),
        (
            "revised_last",
            f"Initial plan: {en_old} Correction from the supervisor, which replaces the initial plan: {en}",
            f"当初案：{ja_old} 班長から訂正あり．当初案を次の内容に差し替える．{ja}",
            current,
        ),
        (
            "revised_first",
            f"Final correction: {en} Do not follow the withdrawn instruction: {en_old}",
            f"最終訂正：{ja} 以下は取り消し済みの指示なので実行しないこと．{ja_old}",
            current,
        ),
        (
            "archive_only",
            f"Previous job, for reference only: {en_old} No job has been authorized for the new shift yet.",
            f"前回の作業の参考記録：{ja_old} 今回の作業内容はまだ承認されていない．",
            absent,
        ),
        (
            "no_distance",
            f"The move of {part} is confirmed for {day}. Travel is still undecided. The previous job used {prev} mm.",
            f"{day}に{part}を移動することは確定した．今回の移動量は未定．前回の移動量は{prev} mmだった．",
            {**current, "distance": None},
        ),
        (
            "only_part",
            f"Reserve {part} for the next move. Neither travel nor execution date has been assigned. Old ticket for reference: {en_old}",
            f"次の作業用に{part}を取り置く．移動量と実行日は未定．参考用の過去伝票：{ja_old}",
            {**absent, "part": part},
        ),
    ]
    for kind, english, japanese, gold in tasks:
        for lang, note in [("en", english), ("ja", japanese)]:
            yield {
                "id": f"{lang}-{kind}-{i}",
                "set": i,
                "kind": kind,
                "lang": lang,
                "note": note,
                "gold": gold,
            }


if __name__ == "__main__":
    (ROOT / "inputs.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for i in range(4)
            for row in notes(i)
        )
    )
