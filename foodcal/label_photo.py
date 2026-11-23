"""Local OCR suggestions from packaging. The caller must confirm every label."""

import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile
from threading import Lock
import unicodedata


COMPILER = Path("/usr/bin/clang")
SOURCE = Path(__file__).with_name("package_label_ocr.m")
NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
MASS = rf"(?<![\d.<+\-])({NUMBER})\s*(?:g\b|公克|克)"
PER_MASS = re.compile(rf"(?:每|\bper)\s*{MASS}", re.I)
SERVING = re.compile(r"(?:份量|每份|serving\s+size|size\s+per\s+serving)", re.I)
SERVING_COLUMN = re.compile(r"(?:每份|\bper\s+serving)", re.I)
CONTAINER_COLUMN = re.compile(r"(?:^\s*per\s+container\b|\bper\s+serving\b.*\bper\s+container\b|每份.*每(?:包|盒))", re.I)
NET = re.compile(r"(?:[净淨](?:含量|重)|\bnet\s*(?:wt\.?|weight|contents?))", re.I)
ENERGY = re.compile(r"(?:能量|热量|熱量|\benergy\b|\bcalories\b)", re.I)
ENERGY_AMOUNT = re.compile(rf"(?<![\d.<+\-])({NUMBER})\s*(kcal\b|k\s*j\b|千焦(?:耳)?|千卡|大卡)", re.I)
CALORIES = re.compile(rf"\bcalories\s*[:：]?\s*({NUMBER})(?![\d.,])", re.I)
_LOCK = Lock()
_BUILD = None


def available():
    return platform.system() == "Darwin" and COMPILER.is_file() and SOURCE.is_file()


def _line_texts(observations):
    """Rejoin OCR tokens on the same baseline without combining other rows."""
    accepted = []
    for row in observations:
        text = unicodedata.normalize("NFKC", row["text"]).strip()
        box = row["box"]
        if text and row["confidence"] >= .5 and len(box) == 4:
            accepted.append(((box[1]+box[3])/2, box[3]-box[1], box[0], text))
    lines = []
    for y, height, left, text in sorted(accepted):
        if not lines or abs(y - lines[-1][0]) > max(.004, .35 * min(height, lines[-1][1])):
            lines.append((y, height, []))
        lines[-1][2].append((left, text))
    return [" ".join(text for _, text in sorted(line)) for _, _, line in lines]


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
                amount = float(number.replace(",", ""))
                unit = "kcal" if raw_unit.casefold() in ("kcal", "千卡", "大卡") else "kJ"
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
        return preview_from_lines(_line_texts(json.loads(result.stdout)))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise RuntimeError("本机未能读出包装标签，可直接照录。") from error
