"""Terminal interface for blind human evaluation: one prompt, its anonymised answers, scores.

    python -m scripts.blind_eval_tui results/evaluation/blind_eval.csv \
        --out results/evaluation/blind_eval_rater1.csv

Reads the table written by `run_evaluation blind-export` and saves every score at once to
`--out`, a copy of that table with `fluency`, `correctness` and `comment` filled in, ready for
`run_evaluation blind-aggregate`. Running it again on the same `--out` resumes where the rater
stopped. Keys: up/down pick an answer and criterion, left/right or 1-5 set the score,
w/s scroll the text (W/S, PgUp/PgDn or space by a page), Enter/n next prompt, p previous,
c comment, q quit.
"""

import argparse
import curses
import locale
import os
import textwrap
from pathlib import Path

import pandas as pd

CRITERIA = ("fluency", "correctness")
LABELS = {"fluency": "мовлення", "correctness": "правильність"}
HINTS = {
    "fluency": "природна, граматична українська",
    "correctness": "робить те, що просить промпт (резюме правдиве, інструкції виконані)",
}
SCORES = ("1", "2", "3", "4", "5")
KEY_COLUMNS = ["item_id", "letter"]
SCROLL_LINES = 3
SCROLL_DOWN = ("s", "і", "ы")  # Latin, Ukrainian and Russian layouts
SCROLL_UP = ("w", "ц")
ARROWS = dict(A=curses.KEY_UP, B=curses.KEY_DOWN, C=curses.KEY_RIGHT, D=curses.KEY_LEFT)
ESCAPE_SEQUENCES = {
    **{f"{prefix}{code}": key for prefix in "[O" for code, key in ARROWS.items()},
    "[5~": curses.KEY_PPAGE,
    "[6~": curses.KEY_NPAGE,
}


def load_session(blind_path, out_path):
    """The blind table, with the scores already saved in `out_path` (if it exists) filled in."""
    table = pd.read_csv(blind_path, dtype=str, keep_default_na=False)
    missing = {*KEY_COLUMNS, "prompt", "response", *CRITERIA} - set(table.columns)
    if missing:
        raise ValueError(f"{blind_path} is not a blind-export table: no {sorted(missing)}.")
    if "comment" not in table:
        table["comment"] = ""
    out_path = Path(out_path)
    if out_path.exists():
        saved = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        if sorted(zip(saved["item_id"], saved["letter"])) != sorted(
            zip(table["item_id"], table["letter"])
        ):
            raise ValueError(f"{out_path} was made from a different blind table.")
        saved = saved.set_index(KEY_COLUMNS)
        index = pd.MultiIndex.from_frame(table[KEY_COLUMNS])
        for column in (*CRITERIA, "comment"):
            if column in saved:
                table[column] = saved[column].reindex(index).to_numpy()
    return table


def save_session(table, out_path):
    """Write atomically, so a crash or Ctrl+C never leaves a half-written file."""
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    table.to_csv(tmp, index=False)
    os.replace(tmp, out_path)


def item_ids(table):
    return list(dict.fromkeys(table["item_id"]))


def is_scored(table, rows):
    return all(table.loc[rows, criterion].isin(SCORES).all() for criterion in CRITERIA)


def scored_count(table):
    return int(table[list(CRITERIA)].isin(SCORES).all(axis=1).sum())


def first_unscored(table):
    for position, item in enumerate(item_ids(table)):
        if not is_scored(table, table.index[table["item_id"] == item]):
            return position
    return 0


def step_score(value, delta):
    """Left/right on a score: empty goes to 1 (right) or 5 (left), then 1..5 without wrapping."""
    if value not in SCORES:
        return "1" if delta > 0 else "5"
    return str(min(5, max(1, int(value) + delta)))


def wrap(text, width):
    lines = []
    for paragraph in str(text).splitlines() or [""]:
        lines.extend(textwrap.wrap(paragraph, width, replace_whitespace=False) or [""])
    return lines


class Rater:
    def __init__(self, screen, table, out_path):
        self.screen = screen
        self.table = table
        self.out_path = out_path
        self.items = item_ids(table)
        self.position = first_unscored(table)
        self.field = 0  # index into (answer, criterion) pairs of the current item
        self.scroll = 0
        self.message = ""
        self.last_view = None

    # ---- current item ----
    def rows(self):
        return list(self.table.index[self.table["item_id"] == self.items[self.position]])

    def fields(self):
        return [(row, criterion) for row in self.rows() for criterion in CRITERIA]

    def go_to(self, position):
        self.position = max(0, min(len(self.items) - 1, position))
        self.field, self.scroll = 0, 0

    # ---- layout ----
    def body_lines(self, width):
        """Text lines of the prompt and answers, and the line where each answer starts."""
        rows = self.rows()
        first = self.table.loc[rows[0]]
        lines = [(f"ПРОМПТ ({first.get('source', '')})", curses.A_BOLD)]
        lines += [(line, 0) for line in wrap(first["prompt"], width)]
        starts = {}
        for row in rows:
            lines.append(("", 0))
            starts[row] = len(lines)
            letter = self.table.at[row, "letter"]
            lines.append((f"── Відповідь {letter} " + "─" * max(0, width - 16), curses.A_BOLD))
            lines += [(line, 0) for line in wrap(self.table.at[row, "response"], width)]
        return lines, starts

    def panel_lines(self):
        lines = []
        for index, (row, criterion) in enumerate(self.fields()):
            value = self.table.at[row, criterion]
            letter = self.table.at[row, "letter"] if criterion == CRITERIA[0] else " "
            cells = "".join(f"[{s}]" if s == value else f" {s} " for s in SCORES)
            text = f" {letter}  {LABELS[criterion]:<13}{cells}"
            if criterion == CRITERIA[-1] and self.table.at[row, "comment"]:
                text += f"   коментар: {self.table.at[row, 'comment']}"
            lines.append((text, index == self.field))
        return lines

    def draw(self):
        screen = self.screen
        screen.erase()
        height, width = screen.getmaxyx()
        panel = self.panel_lines()
        panel_top = max(3, height - len(panel) - 3)
        body_height = panel_top - 2
        lines, starts = self.body_lines(max(20, width - 2))
        self.scroll = max(0, min(self.scroll, max(0, len(lines) - body_height)))
        view = (self.position, self.scroll, width, height)
        if view != self.last_view:
            # Repaint everything when the text moves: the older ncurses on macOS updates
            # lines of Cyrillic text only in part, so the old text stayed on screen.
            screen.clearok(True)
            self.last_view = view

        done = scored_count(self.table)
        status = "✓ оцінено" if is_scored(self.table, self.rows()) else "не всі оцінки"
        header = (
            f" {self.position + 1}/{len(self.items)}  {self.items[self.position]}  ·  {status}"
            f"  ·  усього {done}/{len(self.table)}  ·  {self.out_path.name}"
        )
        self.put(0, 0, header.ljust(width), curses.A_REVERSE)
        for y, (text, attr) in enumerate(lines[self.scroll : self.scroll + body_height], 1):
            self.put(y, 1, text, attr)
        if len(lines) > body_height:
            shown = min(100, round(100 * (self.scroll + body_height) / len(lines)))
            self.put(
                panel_top - 1, 1, f"↕ текст: {shown}%  (w/s прокрутка, W/S сторінка)", curses.A_DIM
            )

        self.put(panel_top, 0, "─" * (width - 1), curses.A_DIM)
        for y, (text, selected) in enumerate(panel, panel_top + 1):
            self.put(y, 0, text, curses.A_REVERSE if selected else 0)
        _, criterion = self.fields()[self.field]
        hint = self.message or f"{LABELS[criterion]}: {HINTS[criterion]}"
        self.put(height - 2, 1, hint, curses.A_BOLD if self.message else curses.A_DIM)
        keys = "↑↓ поле  ←→/1-5 оцінка  w/s текст  Enter/n далі  p назад  c коментар  q вийти"
        self.put(height - 1, 1, keys, curses.A_DIM)
        self.message = ""
        return starts, body_height

    def put(self, y, x, text, attr=0):
        height, width = self.screen.getmaxyx()
        if 0 <= y < height and x < width - 1:
            try:
                self.screen.addnstr(y, x, text, width - 1 - x, attr)
            except curses.error:
                pass

    # ---- input ----
    def read_key(self):
        """A key; arrow sequences curses did not translate (\\e[A or \\eOA) become KEY_* codes."""
        key = self.screen.get_wch()
        if key != "\x1b":
            return key
        self.screen.nodelay(True)
        sequence = ""
        try:
            while len(sequence) < 4:
                try:
                    char = self.screen.get_wch()
                except curses.error:
                    break
                sequence += char if isinstance(char, str) else ""
                if sequence[-1:].isalpha() or sequence[-1:] == "~":
                    break
        finally:
            self.screen.nodelay(False)
        return ESCAPE_SEQUENCES.get(sequence, key)

    def set_score(self, value):
        row, criterion = self.fields()[self.field]
        self.table.at[row, criterion] = value
        save_session(self.table, self.out_path)

    def show_answer(self, starts, body_height):
        """Scroll so that the answer being scored is on screen."""
        row, _ = self.fields()[self.field]
        start = starts[row]
        if not self.scroll <= start < self.scroll + body_height - 2:
            self.scroll = max(0, start - 1)

    def ask_comment(self):
        row, _ = self.fields()[self.field]
        letter = self.table.at[row, "letter"]
        text = list(self.table.at[row, "comment"])
        curses.curs_set(1)
        height, width = self.screen.getmaxyx()
        while True:
            prompt = f"Коментар до {letter} (Enter — зберегти, Esc — скасувати): "
            self.put(height - 2, 1, " " * (width - 3))
            self.put(height - 2, 1, prompt + "".join(text)[-(width - len(prompt) - 4) :])
            self.screen.refresh()
            key = self.screen.get_wch()
            if key in ("\n", "\r", curses.KEY_ENTER):
                self.table.at[row, "comment"] = "".join(text).strip()
                save_session(self.table, self.out_path)
                break
            if key == "\x1b":
                break
            if key in ("\x7f", "\b", curses.KEY_BACKSPACE):
                text = text[:-1]
            elif isinstance(key, str) and key.isprintable():
                text.append(key)
        curses.curs_set(0)

    def run(self):
        curses.curs_set(0)
        self.screen.keypad(True)
        while True:
            starts, body_height = self.draw()
            key = self.read_key()
            fields = self.fields()
            if key in ("q", "й"):
                save_session(self.table, self.out_path)
                return
            if key == curses.KEY_UP:
                self.field = (self.field - 1) % len(fields)
                self.show_answer(starts, body_height)
            elif key in (curses.KEY_DOWN, "\t"):
                self.field = (self.field + 1) % len(fields)
                self.show_answer(starts, body_height)
            elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
                row, criterion = fields[self.field]
                delta = 1 if key == curses.KEY_RIGHT else -1
                self.set_score(step_score(self.table.at[row, criterion], delta))
            elif key in SCORES:
                self.set_score(key)
            elif key in ("0", curses.KEY_DC):
                self.set_score("")
            elif key in SCROLL_DOWN:
                self.scroll += SCROLL_LINES
            elif key in SCROLL_UP:
                self.scroll = max(0, self.scroll - SCROLL_LINES)
            elif key in (curses.KEY_NPAGE, " ", "S", "І"):
                self.scroll += body_height - 2
            elif key in (curses.KEY_PPAGE, "W", "Ц"):
                self.scroll = max(0, self.scroll - (body_height - 2))
            elif key in ("\n", "\r", curses.KEY_ENTER, "n", "т"):
                if self.position == len(self.items) - 1:
                    self.message = (
                        "Це останній промпт. Усе оцінено — можна виходити (q)."
                        if scored_count(self.table) == len(self.table)
                        else "Це останній промпт; неоцінені ще лишились (p — назад)."
                    )
                else:
                    if not is_scored(self.table, self.rows()):
                        self.message = (
                            "Попередній промпт оцінено не повністю — можна повернутися (p)."
                        )
                    self.go_to(self.position + 1)
            elif key in ("p", "з"):
                self.go_to(self.position - 1)
            elif key in ("c", "с"):
                self.ask_comment()
            elif key == curses.KEY_RESIZE:
                curses.update_lines_cols()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "blind", type=Path, help="blind_eval.csv from `run_evaluation blind-export`"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="this rater's file, e.g. blind_eval_rater1.csv"
    )
    args = parser.parse_args(argv)
    if args.out.resolve() == args.blind.resolve():
        parser.error("--out must be a separate file, so the blank table stays blank.")
    table = load_session(args.blind, args.out)
    save_session(table, args.out)
    locale.setlocale(locale.LC_ALL, "")
    os.environ.setdefault("ESCDELAY", "25")
    curses.wrapper(lambda screen: Rater(screen, table, args.out).run())
    print(f"Збережено: {args.out}  ({scored_count(table)}/{len(table)} відповідей оцінено)")


if __name__ == "__main__":
    main()
