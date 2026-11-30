"""TUM の BMW i3 "Battery and Heating Data in Real Driving Cycles" の読み出し。

出典: IEEE DataPort, DOI 10.21227/6jr9-5235 (CC BY 4.0)。取得の記録は data/tum_bmw_i3/_fetch_log.csv。

- 測定: TripA01〜32 (夏。readme では一部の量が欠ける)、TripB01〜38 (冬。量がそろう)
- 形式: 区切りは ';'、文字コードは Latin-1 (列名の '°')。列の数は走行で違う (A は 23〜28、B は 48)
- 走行の一覧: Overview.xlsx (日付・経路・天気・電池の温度と SoC の始めと終わり・外気温・距離・時間・注記)

ここでは列名を短い名前に置き換えるだけで、単位の換算・符号の補正・補完はしない。
意味・単位・符号の検証は scripts/validate/validate_tum_i3_signals.py (結果は docs/phenomena/cold_regen.md §7)。
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

from ..config import REPO_ROOT

DEFAULT_DIR = REPO_ROOT / "data" / "tum_bmw_i3" / "extracted"

# 元の列名 (前後の空白を除いたもの) → 短い名前。単位は元の列名のまま (未検証)。
COLUMNS = {
    "Time [s]": "t_s",
    "Velocity [km/h]": "v_kmh",
    "Velocity [km/h]]]": "v_kmh",   # TripB38 だけ列名が崩れている (2026-11-27 に確認)
    "Elevation [m]": "elev_m",
    "Throttle [%]": "throttle_pct",
    "Motor Torque [Nm]": "torque_nm",
    "Longitudinal Acceleration [m/s^2]": "ax_mps2",
    "Regenerative Braking Signal": "regen_signal",
    "Battery Voltage [V]": "batt_v",
    "Battery Current [A]": "batt_a",
    "Battery Temperature [°C]": "batt_temp_c",
    "max. Battery Temperature [°C]": "batt_temp_max_c",
    "SoC [%]": "soc_pct",
    "displayed SoC [%]": "soc_disp_pct",
    "min. SoC [%]": "soc_min_pct",
    "max. SoC [%)": "soc_max_pct",
    "Heating Power CAN [kW]": "heat_can_kw",
    "Heating Power LIN [W]": "heat_lin_w",
    "Requested Heating Power [W]": "heat_req_w",
    "AirCon Power [kW]": "aircon_kw",
    "Heater Signal": "heater_signal",
    "Heater Voltage [V]": "heater_v",
    "Heater Current [A]": "heater_a",
    "Ambient Temperature [°C]": "ambient_c",
    "Ambient Temperature Sensor [°C]": "ambient_sensor_c",
    "Coolant Temperature Heatercore [°C]": "coolant_heatercore_c",
    "Cabin Temperature Sensor [°C]": "cabin_c",
}


def trip_files(data_dir: str | Path = DEFAULT_DIR) -> list[Path]:
    return sorted(Path(data_dir).glob("Trip[AB][0-9][0-9].csv"))


def load_trip(path: str | Path) -> pd.DataFrame:
    """1 走行の CSV を読み、列名を短い名前に置き換える (知らない列は元の名前のまま残す)。"""
    df = pd.read_csv(path, sep=";", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns=COLUMNS)


def load_overview(data_dir: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    """Overview.xlsx の 1 枚目を読む (openpyxl を使わず、xlsx の XML を直接読む)。空の行は除く。"""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(Path(data_dir) / "Overview.xlsx")
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v = c.find("m:v", ns)
            if v is None:
                continue
            cells[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(cells)
    header = rows[0]
    cols = sorted(header, key=lambda k: (len(k), k))
    recs = [{header[k]: r.get(k) for k in cols} for r in rows[1:] if str(r.get("A", "")).startswith("Trip")]
    df = pd.DataFrame(recs)
    for c in df.columns:
        if c not in ("Trip", "Date", "Route/Area", "Weather", "Fan", "Note"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df
