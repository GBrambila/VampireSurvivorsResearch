"""Leitura e limite térmico compartilhados pela bancada e pelo treinador."""

import argparse
import csv
from datetime import datetime
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter, time


THERMAL_LIMIT_C = 85.0
MAX_SAMPLE_AGE_S = 3.0
POLL_SECONDS = 0.25


class ThermalStop(RuntimeError):
    """A carga deve parar por excesso de temperatura ou perda da leitura."""


class HWiNFOLog:
    def __init__(self, path: Path, separator: str, column: str, time_format: str):
        if not column.endswith("[°C]"):
            raise ValueError("A coluna de temperatura do HWiNFO deve indicar a unidade [°C]")
        self.path = path
        self.separator = separator
        self.column = column
        self.time_format = time_format
        self.offset = 0
        self.header = None
        self.latest = None
        self.peak = 0.0

    def read(self) -> dict:
        with self.path.open("rb") as stream:
            if stream.seek(0, os.SEEK_END) < self.offset:
                raise ValueError("O CSV do HWiNFO foi truncado")
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # A última linha ainda pode estar sendo escrita.
                try:
                    text = line.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = line.decode("cp1252")
                row = next(csv.reader([text], delimiter=self.separator, strict=True))
                if self.header is None:
                    self.header = [field.strip() for field in row]
                    if self.header.count(self.column) != 1 or self.header.index(self.column) < 2:
                        raise ValueError(f"O CSV precisa conter uma coluna de CPU com o nome {self.column}")
                    self.index = self.header.index(self.column)
                else:
                    self._read_row(row)
                self.offset += len(line)
        if self.latest is None:
            raise ValueError("O CSV ainda não contém uma leitura completa do HWiNFO")
        return self.latest

    def _read_row(self, row: list[str]) -> None:
        if len(row) != len(self.header):
            raise ValueError("Confira o separador do CSV do HWiNFO e o separador decimal")
        date, clock = row[0].strip(), row[1].strip().replace(",", ".")
        measured_at = datetime.strptime(f"{date} {clock}", self.time_format).timestamp()
        temperature = float(row[self.index].strip().replace(",", "."))
        if not isfinite(temperature) or not 0 < temperature <= 150:
            raise ValueError("Valor de temperatura inválido no CSV do HWiNFO")
        self.peak = max(self.peak, temperature)
        self.latest = {"sensor": f"HWiNFO {self.column}", "temperature_c": temperature,
                       "measured_at_unix": measured_at, "peak_c": self.peak}


class ThermalMonitor:
    def __init__(self, path: Path | None, hwinfo: HWiNFOLog | None = None):
        self.path = path
        self.hwinfo = hwinfo
        self.sensor = None
        self.initial_c = None
        self.peak_c = None
        self.next_poll = 0.0

    @property
    def source(self) -> Path | None:
        return self.hwinfo.path if self.hwinfo is not None else self.path

    def summary(self) -> dict:
        return {"sensor": self.sensor, "initial_c": self.initial_c, "peak_c": self.peak_c, "limit_c": THERMAL_LIMIT_C}

    def poll(self) -> None:
        if perf_counter() >= self.next_poll:
            self.check()

    def check(self) -> None:
        self.next_poll = perf_counter() + POLL_SECONDS
        if self.source is None:
            return
        try:
            sample = self.hwinfo.read() if self.hwinfo is not None else json.loads(self.path.read_bytes())
            sensor, current, measured_at = (sample[name] for name in ("sensor", "temperature_c", "measured_at_unix"))
            peak = sample.get("peak_c", current)
            valid = (isinstance(sensor, str) and bool(sensor.strip()) and self.sensor in (None, sensor)
                     and all(type(v) in (int, float) and isfinite(v) for v in (current, peak, measured_at))
                     and 0 < current <= peak <= 150 and 0 <= time() - measured_at <= MAX_SAMPLE_AGE_S)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
            raise ThermalStop("thermal_sensor_unavailable") from exc
        if not valid:
            raise ThermalStop("thermal_sensor_unavailable")
        self.sensor = sensor
        if self.initial_c is None:
            self.initial_c = current
        self.peak_c = peak if self.peak_c is None else max(peak, self.peak_c)
        if self.peak_c >= THERMAL_LIMIT_C:
            raise ThermalStop("thermal_limit")


def add_thermal_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--thermal-sample", type=Path, help="JSON atualizado pelo leitor do sensor da CPU")
    source.add_argument("--hwinfo-csv", type=Path, help="CSV local com o log de sensores ativo no HWiNFO")
    parser.add_argument("--hwinfo-column", default="CPU (Tctl/Tdie) [°C]", help="Nome exato da coluna da CPU em °C")
    parser.add_argument("--hwinfo-separator", choices=(",", ";"), default=",", help="Separador do CSV do HWiNFO")
    parser.add_argument("--hwinfo-time-format", default="%d.%m.%Y %H:%M:%S.%f",
                        help="Formato strptime das colunas de data e hora do CSV do HWiNFO")


def thermal_from_args(args: argparse.Namespace) -> ThermalMonitor:
    hwinfo = (HWiNFOLog(args.hwinfo_csv, args.hwinfo_separator, args.hwinfo_column, args.hwinfo_time_format)
              if args.hwinfo_csv is not None else None)
    return ThermalMonitor(args.thermal_sample, hwinfo)
