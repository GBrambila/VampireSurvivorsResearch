"""Avaliação de desenvolvimento com episódios e políticas isolados do treino."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from io import BytesIO
import multiprocessing
from os import getpid
import signal
from time import process_time

import torch

from .checkpoint import stochastic_policy_action
from .evaluate import _summary, evaluate
from .performance import numeric_thread_limits, peak_rss_bytes


def _action(policy, poll):
    def predict(observation):
        poll()
        action, _ = policy.predict(observation, deterministic=True)
        return int(action.item())

    return predict


_worker_policy = None
_worker_stop = None
INFERENCE_KEYS = {"deterministic": "ppo", "stochastic": "ppo_stochastic"}


def _initialize_worker(policy_class, options, state, stop):
    global _worker_policy, _worker_stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # A política tem rede, pesos e RNG próprios. O Adam do treino fica no pai.
    _worker_policy = policy_class(**options)
    _worker_policy.load_state_dict(torch.load(BytesIO(state), weights_only=True), strict=True)
    _worker_policy.set_training_mode(False)
    _worker_stop = stop


def _evaluate_seed(config, settings, seed, encoder, mode):
    def poll():
        if _worker_stop.is_set():
            raise InterruptedError("Avaliação interrompida")

    start = process_time()
    agents = ({"agent": _action(_worker_policy, poll)} if mode == "deterministic" else
              {"stochastic_agent": lambda episode_seed: stochastic_policy_action(_worker_policy, episode_seed)})
    result = evaluate(config, settings, (seed,), references=(), encoder=encoder, poll=poll, **agents)
    return result["policies"][INFERENCE_KEYS[mode]]["episodes"][0], getpid(), process_time() - start, peak_rss_bytes()


def evaluate_development(policy, config, experiment, encoder, poll, *, evaluate_serial=evaluate) -> dict:
    seeds = experiment.seeds.development
    settings = experiment.environment
    return evaluate_policy_panel(policy, config, settings, seeds, encoder, experiment.evaluation_workers, poll,
                                 modes=("deterministic",), evaluate_serial=evaluate_serial)


def evaluate_policy_panel(policy, config, settings, seeds, encoder, workers, poll, *,
                          modes, evaluate_serial=evaluate) -> dict:
    count = min(workers, len(seeds) * len(modes))
    if count == 1:
        mode = policy.training
        try:
            agents = {"agent": _action(policy, poll)} if "deterministic" in modes else {}
            if "stochastic" in modes:
                agents.update(stochastic_agent=lambda seed: stochastic_policy_action(policy, seed), poll=poll)
            return evaluate_serial(config, settings, seeds, references=(), encoder=encoder, **agents)
        finally:
            policy.set_training_mode(mode)

    poll()
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    options = dict(policy._get_constructor_parameters(), share_features_extractor=policy.share_features_extractor)
    state = BytesIO()
    torch.save(policy.state_dict(), state)
    episodes = {}
    with numeric_thread_limits(), ProcessPoolExecutor(
        max_workers=count, mp_context=ctx, initializer=_initialize_worker,
        initargs=(type(policy), options, state.getvalue(), stop),
    ) as executor:
        pending = {executor.submit(_evaluate_seed, config, settings, seed, encoder, mode): (mode, seed)
                   for mode in modes for seed in seeds}
        try:
            while pending:
                poll()
                done, _ = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for task in done:
                    episodes[pending.pop(task)] = task.result()
        except BaseException:
            stop.set()
            for task in pending:
                task.cancel()
            raise
    policies, worker_peaks = {}, {}
    cpu_seconds = 0.0
    for mode in modes:
        rows = []
        for seed in seeds:
            row, worker, cpu, memory = episodes[mode, seed]
            rows.append(row)
            cpu_seconds += cpu
            if memory is not None:
                worker_peaks[worker] = max(worker_peaks.get(worker, 0), memory)
        policies[INFERENCE_KEYS[mode]] = {"summary": _summary(rows), "episodes": rows}
    return {"settings": asdict(settings), "seeds": list(seeds), "policies": policies,
            "worker_cpu_seconds": cpu_seconds,
            "sum_worker_peak_rss_bytes": sum(worker_peaks.values()) if worker_peaks else None}
