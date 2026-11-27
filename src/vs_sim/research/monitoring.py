"""Publicação local de avaliações e checkpoints para leitores independentes."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep


STATUS_FILE = "monitor.json"
METRICS_FILE = "development.jsonl"
STATUS_VERSION = 1


def atomic_json(path: Path, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(prefix=".publish-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(data, encoding="utf-8")
        for attempt in range(6):
            try:
                staged.replace(path)
                break
            except PermissionError:
                # Um handle de leitura pode atrasar a substituição no Windows.
                if attempt == 5:
                    raise
                sleep(0.01)


@contextmanager
def writer_lock(run: Path):
    """Bloqueio liberado pelo sistema operacional quando o escritor sai."""
    with (run / ".writer.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"O treino já tem um escritor ou a pasta não permite bloqueio: {run}") from exc
        yield


def read_status(run: Path) -> dict:
    status = json.loads((run / STATUS_FILE).read_bytes())
    if (not isinstance(status, dict) or status.get("format_version") != STATUS_VERSION
            or not isinstance(status.get("status"), str) or not isinstance(status.get("recent"), list)
            or any(name not in status for name in ("best", "latest"))):
        raise ValueError("Formato de monitor PPO incompatível")
    return status


def published_checkpoint(run: Path, status: dict, which: str) -> Path:
    record = status[which]
    if record is None:
        raise ValueError("O treino ainda não publicou um checkpoint")
    relative = Path(record["checkpoint"])
    if relative.parent != Path("checkpoints") or not relative.name.startswith("step-"):
        raise ValueError("Caminho de checkpoint inválido no monitor PPO")
    return run / relative


class RunJournal:
    def __init__(self, run: Path):
        self.run = run
        if (run / STATUS_FILE).exists():
            self.state = read_status(run)
        else:
            self.state = {"format_version": STATUS_VERSION, "latest": None, "best": None, "recent": []}

    def _publish(self, **changes) -> None:
        state = {**self.state, **changes}
        atomic_json(self.run / STATUS_FILE, state)
        self.state = state

    def set_status(self, status: str, stop_reason: str | None = None) -> None:
        self._publish(status=status, stop_reason=stop_reason)

    def would_select(self, mean_return: float) -> bool:
        best = self.state["best"]
        return best is None or mean_return > best["summary"]["return"]["mean"]

    def record(self, evaluation: dict) -> None:
        # O checkpoint já existe e é imutável quando o registro se torna visível.
        line = json.dumps(evaluation, ensure_ascii=False, allow_nan=False) + "\n"
        with (self.run / METRICS_FILE).open("a", encoding="utf-8") as log:
            log.write(line)
        reference = {name: evaluation[name] for name in (
            "checkpoint", "timesteps", "training_seconds", "transitions_per_second", "phase", "summary",
        )}
        best = reference if evaluation["selected_as_best"] else self.state["best"]
        self._publish(latest=reference, best=best, recent=[*self.state["recent"][-2:], reference])
