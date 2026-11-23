"""Local OCR suggestions from packaging. The caller must confirm every label."""

import json
import math
from pathlib import Path
import platform
import re
import subprocess
import tempfile
from threading import Lock
from typing import NamedTuple
import unicodedata


COMPILER = Path("/usr/bin/clang")
SOURCE = Path(__file__).with_name("package_label_ocr.m")
NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
MASS = rf"(?<![\d.<+\-])({NUMBER})\s*(?:g\b|公克|克)"
PER_MASS = re.compile(rf"(?:每|\bper)\s*{MASS}", re.I)
SERVING = re.compile(r"(?:份量|每份|serving\s+size|size\s+per\s+serving)", re.I)
SERVING_COLUMN = re.compile(r"(?:每份|\bper\s+serving)", re.I)
CONTAINER_COLUMN = re.compile(
    r"(?:^\s*per\s+(?:container|package)\b|\bper\s+serving\b.*\bper\s+(?:container|package)\b|每份.*每(?:包|盒|瓶))",
    re.I,
)
NET = re.compile(r"(?:[净淨](?:含量|重)|\bnet\s*(?:wt\.?|weight|contents?))", re.I)
ENERGY = re.compile(r"(?:能量|热量|熱量|\benergy\b|\bcalories\b)", re.I)
ENERGY_AMOUNT = re.compile(rf"(?<![\d.<+\-])({NUMBER})\s*(kcal\b|k\s*j\b|千焦(?:耳)?|千卡|大卡)", re.I)
CALORIES = re.compile(rf"\bcalories\s*[:：]?\s*({NUMBER})(?![\d.,])", re.I)
SERVING_HEADER = re.compile(r"(?:每份|per\s+serving)(?:\s*/\s*(?:每份|per\s+serving))?", re.I)
PACKAGE_HEADER = re.compile(r"(?:每包|每盒|每瓶|per\s+(?:container|package))(?:\s*/\s*(?:每包|每盒|每瓶|per\s+(?:container|package)))?", re.I)
SERVING_SIZE = re.compile(r"(?:份量|每份(?:含量|量)?|serving\s+size|size\s+per\s+serving)", re.I)
ENERGY_TITLE = re.compile(r"(?:能量|热量|熱量|energy|calories)(?:\s*/\s*(?:能量|热量|熱量|energy))?"
                          r"(?:\s*\(\s*(kcal|k\s*j|千焦(?:耳)?|千卡|大卡)\s*\))?", re.I)
_LOCK = Lock()
_BUILD = None


def available():
    return platform.system() == "Darwin" and COMPILER.is_file() and SOURCE.is_file()


def crop_label_photo(image, crop):
    """Crop coordinates are normalized against the same EXIF-oriented image."""
    if crop is None:
        return image
    if (not isinstance(crop, list) or len(crop) != 4
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in crop)):
        raise ValueError("包装标签的裁剪区域无效。")
    left, top, right, bottom = crop
    bounds = (math.floor(left * image.width), math.floor(top * image.height),
              math.ceil(right * image.width), math.ceil(bottom * image.height))
    if right <= left or bottom <= top or bounds[2] - bounds[0] < 20 or bounds[3] - bounds[1] < 20:
        raise ValueError("请扩大圈选范围，以便读到完整的营养表。")
    return image.crop(bounds)


class TextBox(NamedTuple):
    text: str
    left: float
    top: float
    right: float
    bottom: float


def _baseline_rows(observations):
    """Rejoin OCR tokens on the same baseline without combining other rows."""
    accepted = []
    for row in observations:
        text = unicodedata.normalize("NFKC", row["text"]).strip()
        box = row["box"]
        if text and row["confidence"] >= .5 and len(box) == 4 and box[0] < box[2] and box[1] < box[3]:
            accepted.append(((box[1]+box[3])/2, box[3]-box[1], TextBox(text, *box)))
    lines = []
    for y, height, word in sorted(accepted, key=lambda item: (item[0], item[2].left)):
        if not lines or abs(y - lines[-1][0]) > max(.004, .35 * min(height, lines[-1][1])):
            lines.append((y, height, []))
        lines[-1][2].append(word)
    return [sorted(line, key=lambda box: box.left) for _, _, line in lines]


def _line_texts(observations):
    return [" ".join(word.text for word in row) for row in _baseline_rows(observations)]


def _unit(raw):
    return "kcal" if raw.casefold() in ("kcal", "千卡", "大卡") else "kJ"


def _number(raw):
    return float(raw.replace(",", ""))


def _serving_basis(rows, label, columns):
    table_top = min(word.top for word, _ in columns)
    left = min(label.left, columns[0][0].left)
    right = max(label.right, columns[-1][0].right)
    candidates = {}
    for row in rows:
        nearby = [word for word in row if left - .025 <= word.left < right
                  and word.right <= right + .025 and 0 <= table_top - word.bottom <= .20]
        line = " ".join(word.text for word in nearby)
        marker = SERVING_SIZE.search(line)
        if not marker or NET.search(line) or ENERGY.search(line):
            continue
        remaining = line[marker.end():]
        if following := PER_MASS.search(remaining):
            remaining = remaining[:following.start()]
        for value in re.findall(MASS, remaining, re.I):
            candidates[_number(value)] = line
    return next(iter(candidates.items())) if len(candidates) == 1 else (None, None)


def _heading(word):
    text = word.text.strip(" :")
    if SERVING_HEADER.fullmatch(text):
        return "serving", None
    if PACKAGE_HEADER.fullmatch(text):
        return "package", None
    if match := PER_MASS.fullmatch(text):
        return "grams", _number(match[1])
    return None


def _energy_value(text, unit):
    if match := ENERGY_AMOUNT.fullmatch(text):
        return _number(match[1]), _unit(match[2])
    if unit and re.fullmatch(NUMBER, text):
        return _number(text), unit
    return None


def _same_column(header, value):
    shared = min(header.right, value.right) - max(header.left, value.left)
    return shared >= .50 * min(header.right - header.left, value.right - value.left)


def _column_groups(rows):
    column_rows = []
    for row in rows:
        columns = [(word, heading) for word in row if (heading := _heading(word))]
        if len(columns) >= 2:
            column_rows.append(columns)
    return column_rows


def _column_previews(rows, column_rows, package):
    valid_tables = []
    for row in rows:
        for index, label in enumerate(row):
            if not (title := ENERGY_TITLE.fullmatch(label.text.strip(" :"))):
                continue
            unit = _unit(title[1]) if title[1] else "kcal" if label.text.casefold().strip(" :") == "calories" else None
            values = [(word, _energy_value(word.text, unit)) for word in row[index + 1:] if word.left >= label.right - .01]
            values = [(word, value) for word, value in values if value is not None]
            for columns in column_rows:
                if not 2 <= len(columns) <= 3 or len(values) != len(columns):
                    continue
                if not all(-.006 <= label.top - word.bottom <= .18 for word, _ in columns):
                    continue
                if len({heading for _, heading in columns}) != len(columns):
                    continue
                # Require a complete one-to-one match in the printed order. Ambiguous geometry stays manual.
                matches = [[column for column, (word, _) in enumerate(columns) if _same_column(word, value)]
                           for value, _ in values]
                if matches != [[i] for i in range(len(columns))]:
                    continue
                basis, basis_line = _serving_basis(rows, label, columns)
                options = []
                for (column, (kind, grams)), (printed, (amount, chosen_unit)) in zip(columns, values, strict=True):
                    description = column.text
                    if kind == "serving" and basis is not None:
                        grams, description = basis, f"{column.text} · {basis_line}"
                    elif kind == "package" and "package_grams" in package:
                        grams = package["package_grams"]
                        description = f"{column.text} · {package['recognized_net']}"
                    if grams is None or not 0 < grams <= 5000 or not 0 <= amount <= 209200:
                        continue
                    if amount * 100 / grams / (4.184 if chosen_unit == "kJ" else 1) > 1000:
                        continue
                    options.append({"column": kind, "energy": amount, "unit": chosen_unit, "basis_grams": grams,
                                    "recognized_energy": f"{label.text} {printed.text}"[:180],
                                    "recognized_basis": description[:180]})
                valid_tables.append(options)
    return valid_tables[0] if len(valid_tables) == 1 else []


def preview_from_observations(observations):
    rows = _baseline_rows(observations)
    lines = [" ".join(word.text for word in row) for row in rows]
    result = preview_from_lines(lines)
    if groups := _column_groups(rows):
        result = {key: value for key, value in result.items() if key in ("package_grams", "recognized_net")}
        if options := _column_previews(rows, groups, result):
            result["energy_options"] = options
    return result


def preview_from_lines(lines):
    lines = [unicodedata.normalize("NFKC", line).strip() for line in lines]
    energies, bases, packages = set(), set(), set()
    energy_lines, basis_lines, net_lines = [], [], []
    has_mass_column = has_serving_column = has_container_column = False
    for line in lines:
        has_energy = bool(ENERGY.search(line)) and not re.search(r"calories\s+from\s+fat", line, re.I)
        if has_energy:
            pairs = ENERGY_AMOUNT.findall(line)
            if not pairs and len(re.findall(NUMBER, line)) == 1:
                implicit = CALORIES.search(line)
                pairs = [(implicit[1], "kcal")] if implicit else []
            for number, raw_unit in pairs:
                amount, unit = _number(number), _unit(raw_unit)
                if 0 <= amount <= 209200:
                    energies.add((amount, unit))
                    energy_lines.append(line)

        basis = PER_MASS.findall(line)
        has_mass_column |= bool(basis)
        has_serving_column |= bool(SERVING_COLUMN.search(line))
        has_container_column |= bool(CONTAINER_COLUMN.search(line))
        if not basis and SERVING.search(line) and not NET.search(line):
            basis = re.findall(MASS, line, re.I)
        if basis:
            bases.update(float(n.replace(",", "")) for n in basis)
            basis_lines.append(line)

        marker = NET.search(line)
        if marker:
            net = re.findall(MASS, line[marker.end():], re.I)
            if net and not re.search(r"[×x*]\s*\d", line[marker.end():], re.I):
                packages.update(float(n.replace(",", "")) for n in net)
                net_lines.append(line)

    output = {}
    if len(energies) == 2 and len(bases) == 1:
        values = {unit: amount for amount, unit in energies}
        if len(values) == 2 and abs(values["kcal"] - values["kJ"] / 4.184) <= max(2, .04 * values["kcal"]):
            energies = {(values["kcal"], "kcal")}
    if len(energies) == len(bases) == 1 and not has_container_column and not (has_mass_column and has_serving_column):
        energy, unit = next(iter(energies))
        basis = next(iter(bases))
        if 0 < basis <= 5000 and energy * 100 / basis / (4.184 if unit == "kJ" else 1) <= 1000:
            output.update(energy=energy, unit=unit, basis_grams=basis,
                          recognized_energy=energy_lines[0][:180], recognized_basis=basis_lines[0][:180])
    if len(packages) == 1 and 0 < next(iter(packages)) <= 5000:
        output.update(package_grams=next(iter(packages)), recognized_net=net_lines[0][:180])
    return output


def read_package_photo(image):
    global _BUILD
    if not available():
        raise RuntimeError("此设备暂不支持本机标签识别，可照录包装。")
    try:
        with _LOCK:
            if _BUILD is None:
                build = tempfile.TemporaryDirectory(prefix="foodcal-label-vision-")
                try:
                    subprocess.run([str(COMPILER), "-fobjc-arc", "-framework", "Foundation",
                                    "-framework", "Vision", "-framework", "CoreGraphics",
                                    str(SOURCE), "-o", str(Path(build.name) / "reader")],
                                   stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=35)
                except (OSError, subprocess.SubprocessError):
                    build.cleanup()
                    raise
                _BUILD = build
            command = Path(_BUILD.name) / "reader"
        with tempfile.TemporaryDirectory(prefix="foodcal-label-input-") as folder:
            image.thumbnail((2400, 2400))
            photo = Path(folder) / "label.png"
            image.save(photo, format="PNG")
            result = subprocess.run([str(command), str(photo)], stdin=subprocess.DEVNULL,
                                    capture_output=True, check=True, timeout=15)
        return preview_from_observations(json.loads(result.stdout))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise RuntimeError("本机未能读出包装标签，可直接照录。") from error
