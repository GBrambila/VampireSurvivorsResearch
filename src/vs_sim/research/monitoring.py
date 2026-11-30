"""Publicação local de avaliações e checkpoints para leitores independentes."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep


STATUS_FILE = "monitor.json"
METRICS_FILE = "development.jsonl"
CHECKPOINT_FILE = "checkpoint-publications.jsonl"
STATUS_VERSION = 1
EXPERIMENT_PROGRESS = ("new_transitions", "inherited_transitions", "percent", "wall_seconds",
                       "wall_transitions_per_second", "collection_seconds", "optimization_seconds",
                       "development_seconds", "updates", "thermal")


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
    return _checkpoint_path(run, record)


def _checkpoint_path(run: Path, record: dict) -> Path:
    relative = Path(record["checkpoint"])
    if relative.parent != Path("checkpoints") or not relative.name.startswith("step-"):
        raise ValueError("Caminho de checkpoint inválido no monitor PPO")
    return run / relative


def checkpoint_files_present(path: Path) -> bool:
    try:
        return (path / "manifest.json").is_file() and (path / "model.zip").is_file()
    except OSError:
        return False


def checkpoint_history(run: Path, status: dict | None) -> list[tuple[Path, dict]]:
    """Lista avaliações publicadas na ordem dos passos, mantendo a ordem dos empates."""
    entries = {}

    def add(record: dict | None) -> None:
        if record is None:
            return
        try:
            path = _checkpoint_path(run, record)
            if type(record["timesteps"]) is int and checkpoint_files_present(path):
                entries[path] = record
        except (ValueError, KeyError, TypeError):
            pass

    for name in (METRICS_FILE, CHECKPOINT_FILE):
        try:
            with (run / name).open("rb") as log:
                for line in log:
                    if not line.endswith(b"\n"):
                        break  # O escritor ainda pode estar publicando a última linha.
                    try:
                        add(json.loads(line))
                    except ValueError:
                        continue
        except OSError:
            pass
    if status is not None:
        for record in (status["best"], *status["recent"], status["latest"]):
            add(record)
    return sorted(entries.items(), key=lambda item: item[1]["timesteps"])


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
        if "domain_randomization" in evaluation:
            reference["domain_randomization"] = evaluation["domain_randomization"]
        reference.update((key, evaluation[key]) for key in EXPERIMENT_PROGRESS if key in evaluation)
        best = reference if evaluation["selected_as_best"] else self.state["best"]
        summaries = {}
        if "updates" in evaluation:
            survivor = self.state.get("best_survival")
            if survivor is None or reference["summary"]["time_s"]["mean"] > survivor["summary"]["time_s"]["mean"]:
                survivor = reference
            summaries["best_survival"] = survivor
        self._publish(latest=reference, best=best, recent=[*self.state["recent"][-2:], reference], **summaries)

    def record_checkpoint(self, reference: dict) -> None:
        """Avança latest após a publicação atômica de um ponto sem avaliação."""
        line = json.dumps(reference, ensure_ascii=False, allow_nan=False) + "\n"
        with (self.run / CHECKPOINT_FILE).open("a", encoding="utf-8") as log:
            log.write(line)
        self._publish(latest=reference)
