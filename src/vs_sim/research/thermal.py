"""Leitura e limite térmico compartilhados pela bancada e pelo treinador."""

import argparse
import csv
from datetime import datetime
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter, time


DEFAULT_HWINFO_CSV = Path("reports/rl-parallel/thermal-training.csv")
SUSTAINED_LIMIT_C = 85.0
SUSTAINED_SECONDS = 30.0
THERMAL_LIMIT_C = 90.0
POLL_SECONDS = 5.0
MAX_SAMPLE_AGE_S = 2 * POLL_SECONDS


class ThermalStop(RuntimeError):
    """A leitura atual confirma o limite de temperatura."""

    def __init__(self, current_c: float | None):
        super().__init__("thermal_limit" if current_c is not None else "sensor_unavailable")
        self.current_c = current_c


class HWiNFOLog:
    def __init__(self, path: Path, separator: str, column: str, time_format: str):
        if not column.endswith("[°C]"):
            raise ValueError("A coluna de temperatura do HWiNFO deve indicar a unidade [°C]")
        self.path = path
        self.separator = separator
        self.column = column
        self.time_format = time_format
        self.offset = 0
        self.file_id = None
        self.latest = None

    def read(self) -> tuple[list[dict], bool]:
        lines = []
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            file_id = (stat.st_dev, stat.st_ino)
            new_log = file_id != self.file_id or stat.st_size < self.offset
            if new_log:
                header_line = stream.readline()
                if not header_line.endswith(b"\n"):
                    raise ValueError("O cabeçalho do CSV do HWiNFO está incompleto")
                header = [field.strip() for field in self._fields(header_line)]
                if header.count(self.column) != 1 or header.index(self.column) < 2:
                    raise ValueError(f"O CSV precisa conter uma coluna de CPU com o nome {self.column}")
                self.width = len(header)
                self.index = header.index(self.column)
                self.file_id = file_id
                self.latest = None
                # Na primeira leitura, procure a linha atual perto do fim do arquivo.
                tail = max(65_536, 2 * len(header_line))
                if stat.st_size - stream.tell() > tail:
                    stream.seek(stat.st_size - tail)
                    stream.readline()
                self.offset = stream.tell()
            else:
                stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # A última linha ainda pode estar sendo escrita.
                if new_log:
                    lines[:] = [line]
                else:
                    lines.append(line)
                self.offset += len(line)

        if lines:
            self.latest = None
            readings = [self._read_row(self._fields(line)) for line in lines]
            self.latest = readings[-1]
            return readings, new_log
        if self.latest is None:
            raise ValueError("O CSV ainda não contém uma leitura completa do HWiNFO")
        return [self.latest], new_log

    def _fields(self, line: bytes) -> list[str]:
        try:
            text = line.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = line.decode("cp1252")
        return next(csv.reader([text], delimiter=self.separator, strict=True))

    def _read_row(self, row: list[str]) -> dict:
        if len(row) != self.width:
            raise ValueError("Confira o separador do CSV do HWiNFO e o separador decimal")
        date, clock = row[0].strip(), row[1].strip().replace(",", ".")
        measured_at = datetime.strptime(f"{date} {clock}", self.time_format).timestamp()
        temperature = float(row[self.index].strip().replace(",", "."))
        if not isfinite(temperature) or not 0 < temperature <= 150:
            raise ValueError("Valor de temperatura inválido no CSV do HWiNFO")
        return {"sensor": f"HWiNFO {self.column}", "temperature_c": temperature, "measured_at_unix": measured_at}


class ThermalMonitor:
    def __init__(self, path: Path | None, hwinfo: HWiNFOLog | None = None, *, required: bool = False):
        self.path = path
        self.hwinfo = hwinfo
        self.required = required
        self.sensor = None
        self.initial_c = None
        self.current_c = None
        self.peak_c = None
        self.samples = 0
        self.total_c = 0.0
        self.next_poll = 0.0
        self.hot_since = None
        self.last_sample_at = None
        self.warned = False

    @property
    def source(self) -> Path | None:
        return self.hwinfo.path if self.hwinfo is not None else self.path

    def summary(self) -> dict:
        return {"sensor": self.sensor, "initial_c": self.initial_c, "current_c": self.current_c,
                "peak_c": self.peak_c, "mean_c": self.total_c / self.samples if self.samples else None,
                "samples": self.samples, "limit_c": THERMAL_LIMIT_C}

    def poll(self) -> None:
        if self.source is None:
            if self.required:
                raise ThermalStop(None)
            return
        now = perf_counter()
        if now < self.next_poll:
            return
        self.next_poll = now + POLL_SECONDS
        try:
            if self.hwinfo is not None:
                readings, new_log = self.hwinfo.read()
            else:
                readings, new_log = [json.loads(self.path.read_bytes())], False
            sample = readings[-1]
            sensor, current, measured_at = (sample[name] for name in ("sensor", "temperature_c", "measured_at_unix"))
            wall_time = time()
            if not (isinstance(sensor, str) and sensor.strip()
                    and all(type(v) in (int, float) and isfinite(v) for v in (current, measured_at))
                    and 0 < current <= 150 and 0 <= wall_time - measured_at <= MAX_SAMPLE_AGE_S):
                raise ValueError("leitura inválida ou desatualizada")
        except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error):
            self.current_c = self.hot_since = self.last_sample_at = None
            if self.required:
                raise ThermalStop(None) from None
            if not self.warned:
                print(f"Aviso de temperatura. Leitura indisponível em {self.source}. A execução continua.",
                      file=sys.stderr, flush=True)
                self.warned = True
            return

        if new_log or self.sensor != sensor:
            self.hot_since = self.last_sample_at = None
        self.sensor = sensor
        self.current_c = current
        if self.initial_c is None:
            self.initial_c = current
        if not self.required and measured_at != self.last_sample_at:
            self.samples += 1
            self.total_c += current
            self.peak_c = current if self.peak_c is None else max(current, self.peak_c)
        emergency = None
        for reading in readings:
            timestamp = reading["measured_at_unix"]
            temperature = reading["temperature_c"]
            if self.required and timestamp != self.last_sample_at:
                self.samples += 1
                self.total_c += temperature
                self.peak_c = temperature if self.peak_c is None else max(temperature, self.peak_c)
            if self.required and 0 <= wall_time - timestamp <= MAX_SAMPLE_AGE_S and temperature >= THERMAL_LIMIT_C:
                emergency = temperature
            if (self.last_sample_at is not None and not 0 <= timestamp - self.last_sample_at <= MAX_SAMPLE_AGE_S):
                self.hot_since = None
            if temperature < SUSTAINED_LIMIT_C:
                self.hot_since = None
            elif self.hot_since is None:
                self.hot_since = timestamp
            self.last_sample_at = timestamp

        if emergency is not None:
            raise ThermalStop(emergency)
        if current >= THERMAL_LIMIT_C or (self.hot_since is not None and measured_at - self.hot_since >= SUSTAINED_SECONDS):
            raise ThermalStop(current)


def add_thermal_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--thermal-sample", type=Path, help="JSON atualizado pelo leitor do sensor da CPU")
    source.add_argument("--hwinfo-csv", type=Path, help=f"CSV do HWiNFO. Padrão: {DEFAULT_HWINFO_CSV}")
    source.add_argument("--no-thermal-monitor", action="store_true", help="Desativa a leitura de temperatura")
    parser.add_argument("--require-thermal", action="store_true",
                        help="Exige leitura recente e encerra se o sensor ficar indisponível")
    parser.add_argument("--hwinfo-column", default="CPU (Tctl/Tdie) [°C]", help="Nome exato da coluna da CPU em °C")
    parser.add_argument("--hwinfo-separator", choices=(",", ";"), default=",", help="Separador do CSV do HWiNFO")
    parser.add_argument("--hwinfo-time-format", default="%d.%m.%Y %H:%M:%S.%f",
                        help="Formato strptime das colunas de data e hora do CSV do HWiNFO")


def thermal_from_args(args: argparse.Namespace) -> ThermalMonitor:
    required = getattr(args, "require_thermal", False)
    if args.no_thermal_monitor or args.thermal_sample is not None:
        return ThermalMonitor(args.thermal_sample, required=required)
    return ThermalMonitor(None, HWiNFOLog(args.hwinfo_csv or DEFAULT_HWINFO_CSV, args.hwinfo_separator,
                                         args.hwinfo_column, args.hwinfo_time_format), required=required)
