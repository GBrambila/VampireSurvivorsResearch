"""Identidades, suporte e plano congelado da Parte 4.1."""

from dataclasses import asdict, replace
from functools import partial
import json
from math import isfinite
from pathlib import Path

from vs_sim.research.checkpoint import _file_digest, read_checkpoint, runtime_versions
from vs_sim.research.development import INFERENCE_KEYS
from vs_sim.research.episode import EpisodeSettings
from vs_sim.research.monitoring import atomic_json, read_status

from . import ppo_progressive_evaluation as evaluation
from .diagnose_ppo_late_weighting import TAPE
from .ppo_confirmation_common import read_json
from .ppo_curriculum_analysis_data import episode_scalars, validate_return
from .ppo_late_protocol import CONTROL_RUN, checkpoint_hashes, checkpoints_for, verify_control_code
from .ppo_late_weighting import update_digest
from .ppo_preference_data import HISTORY, REPORT, build_manifest
from .ppo_preference_update import BATCH_STATES, MINIBATCHES, PREFERENCE_SEED, TARGET_RATIO, PreferenceLog, PreferenceObserver
from .ppo_progressive_training import json_value, read_update_prefix, train_arm, verified_checkpoints
from .run_ppo_progressive import EVALUATIONS, HASH_SEED, PARENT, RUN, code_hashes
from .run_ppo_selective_experiment import checkpoint_dir, file_hashes


OUTPUT = Path("runs/ppo-experiments/v4-counterfactual-preference-41")
ROLLOUTS = 41
CADENCE = (0, 8, 16, 24, 32, 40, ROLLOUTS)
PAIRS = ((7123, "A1", "F1"), (7124, "A2", "F2"))
ARMS = tuple(arm for _, _, arm in PAIRS)
SAMPLES = ("origin", "A1-041", "A2-041", "F1-041", "F2-041")
CRITERIA = {"test_dominated_mass_max_delta": -.05, "hp120_min_delta_per_mode_exclusive": 0.,
            "hp120_min_delta_mode_mean": 6., "death_before_120_s_max_delta": .05,
            "xp_per_minute_min_ratio": .95, "kills_per_minute_min_ratio": .95,
            "p10_min_delta_s": -10., "reach_315_min_delta": -.05, "return_min_delta": -2.}
PROOF = REPORT / "preparatory-validation.json"
MODULES = ("run_ppo_preference", "ppo_preference_data", "ppo_preference_update", "ppo_preference_protocol",
           "ppo_preference_evaluation", "validate_ppo_preference")


def support():
    manifest, report, vectors = build_manifest()
    REPORT.mkdir(exist_ok=True)
    report = json_value(report)
    path = REPORT / "data-support.json"
    if path.is_file() and read_json(path) != report:
        raise ValueError("O suporte publicado diverge dos rótulos atuais")
    if not path.is_file():
        atomic_json(path, report)
    if report["status"] != "passed":
        raise ValueError("Suporte insuficiente. Consulte data-support.json antes de qualquer atualização")
    manifest = json_value(manifest)
    pairs = REPORT / "pairs.json"
    if pairs.is_file() and read_json(pairs) != manifest:
        raise ValueError("O manifesto congelado diverge do painel")
    if not pairs.is_file():
        atomic_json(pairs, manifest)
    return manifest, vectors, file_hashes(pairs, path)


def archived_episodes(origin, source, sample, file, historical, known):
    raw = read_json(file)
    hashes = checkpoint_hashes(source)
    identities = {Path(path).name: digest for path, digest in hashes.items()}
    settings = EpisodeSettings.from_dict(historical["evaluation"]["archived_settings"])
    if (raw["checkpoint_manifest_sha256"] != identities["manifest.json"]
            or raw["checkpoint_model_sha256"] != identities["model.zip"]
            or raw["scenario_sha256"] != origin.manifest["scenario_sha256"]
            or EpisodeSettings.from_dict(raw["settings"]) != settings
            or tuple(raw["seeds"]) != evaluation.PANELS["main"] or raw["inference"] != "both"
            or raw["split"] != "independent" or raw["stochastic_seed_source"] != "episode_seed"):
        raise ValueError(f"Avaliação histórica incompatível em {file}")
    waves = [(wave.start, wave.end) for wave in origin.config.waves]
    rows = []
    for mode, key in INFERENCE_KEYS.items():
        episodes = raw["policies"][key]["episodes"]
        if tuple(row["seed"] for row in episodes) != evaluation.PANELS["main"]:
            raise ValueError(f"A ordem efetiva das seeds mudou em {file}/{mode}")
        for episode in episodes:
            validate_return(episode, raw["settings"]["reward"])
            task = dict(panel="main", mode=mode, seed=episode["seed"], sample=sample)
            row = evaluation.episode_row(episode, task, waves, settings.horizon_s, str(file), episode["wall_seconds"])
            if (known[row["id"]] != evaluation.episode_digest(row)
                    or episode_scalars(row)["hp_120_unconditional"] is None):
                raise ValueError(f"Partida reaproveitada incompatível ou incompleta: {row['id']}")
            rows.append(row)
    return rows, {**hashes, **file_hashes(file)}


def prepare(manifest, pair_files, poll):
    control_path = CONTROL_RUN / "plan.json"
    historical, digest = read_json(control_path), _file_digest(control_path)
    code = code_hashes()
    verify_control_code(historical["code_sha256"], code)
    origin = read_checkpoint(checkpoint_dir(RUN, PARENT))
    ppo = origin.experiment.ppo
    if (origin.manifest["versions"] != runtime_versions() or historical["runtime"] != runtime_versions()
            or historical["origin_sha256"] != {p.name: _file_digest(p) for p in (origin.model_path, origin.directory / "manifest.json")}
            or historical["scenario_sha256"] != origin.manifest["scenario_sha256"]
            or manifest["scenario_sha256"] != origin.manifest["scenario_sha256"]
            or origin.encoder.version != 4 or ppo.policy_seed != 7123 or ppo.n_envs != 8
            or (ppo.rollout_steps, ppo.batch_size, ppo.epochs) != (2048, 256, 4)
            or (ppo.learning_rate, ppo.gamma, ppo.gae_lambda) != (2.5e-5, .9998, .95)
            or origin.experiment.environment.horizon_s != 487
            or historical["experiment"] != json_value(asdict(replace(origin.experiment, ppo=replace(
                ppo, transitions=historical["new_transitions"]))))):
        raise ValueError("Origem ou configuração do PPO diverge do protocolo V4")

    eval_path = CONTROL_RUN / "evaluation" / "plan.json"
    archived = read_json(eval_path)
    if (archived["training_plan_sha256"] != digest or archived["runtime"] != historical["runtime"]
            or archived["settings"] != historical["evaluation"]["settings"]):
        raise ValueError("O plano de avaliação histórico diverge dos controles")
    reused, files = archived_episodes(origin, origin, "origin", EVALUATIONS / f"step-{PARENT:08d}.json",
                                      historical, archived["reused_sha256"])
    sources = {**files, **pair_files, **manifest["sources_sha256"], **file_hashes(control_path, eval_path)}
    sources.update(file_hashes(TAPE.parent / "results.json", TAPE / "rollout.npz",
                              TAPE / "collection.json", TAPE / "updates.json"))
    controls, arms = {}, {}
    for stream, arm, trial in PAIRS:
        poll()
        if historical["arms"][arm] != {"stream": stream, "clip_mode": "global", "actor_critic_limits": None}:
            raise ValueError(f"Clipping ou stream divergente de {arm}")
        chain = checkpoints_for(arm, historical, digest, poll)
        zero, initial = chain[0]
        eight, prefix = chain[8]
        final, mark = chain[ROLLOUTS]
        if (initial["state"] != historical["initial"] or not mark["prefix"]["equivalent"]
                or prefix["first_rollout"] != historical["pilots"][arm]["first_rollout"]
                or mark["prefix"] != archived["prefix_equivalence"][arm]):
            raise ValueError(f"O controle {arm} não comprovou equivalência no rollout 41")
        log = CONTROL_RUN / arm / "updates.jsonl"
        first = CONTROL_RUN / arm / "first-minibatch.json"
        first_update = read_update_prefix(log, prefix, historical).splitlines()[0]
        controls[trial] = {"control": arm, "first_rollout": prefix["first_rollout"], "first_minibatch": read_json(first)["fingerprints"],
                           "first_update_sha256": update_digest(json.loads(first_update)),
                           "checkpoint": str(final.directory), "start": str(zero.directory)}
        arms[trial] = historical["arms"][arm].copy()
        source_eval = HISTORY / "independent-clipping-confirmation" / f"global-{stream}.json"
        # A bateria foi executada no checkpoint do piloto. O plano histórico já comprovou a identidade do modelo no rollout 41.
        pilot = read_checkpoint(Path(historical["pilots"][arm]["checkpoint"]))
        if mark["state"] != historical["pilots"][arm]["final"]:
            raise ValueError("A versão avaliada do controle diverge da publicação de 41 rollouts")
        rows, files = archived_episodes(origin, pilot, f"{arm}-041", source_eval, historical, archived["reused_sha256"])
        reused.extend(rows)
        sources.update(files)
        sources.update(checkpoint_hashes(final))
        sources.update(checkpoint_hashes(eight))
        sources.update(checkpoint_hashes(zero, continuation=True))
        sources.update(file_hashes(log, first))

    total = ROLLOUTS * ppo.rollout_steps
    code.update(file_hashes(*(Path("scripts") / f"{name}.py" for name in MODULES)))
    plan = {**historical, "kind": "counterfactual_actor_preference_v1", "arms": arms, "pilots": {},
            "controls": controls, "criteria": CRITERIA, "publications": CADENCE,
            "new_rollouts": ROLLOUTS, "new_transitions": total,
            "code_sha256": code, "sources_sha256": sources,
            "experiment": asdict(replace(origin.experiment, ppo=replace(ppo, transitions=total))),
            "original_progressive_plan_sha256": digest,
            "preference": {"batch_states": BATCH_STATES, "minibatches": MINIBATCHES, "rng_seed": PREFERENCE_SEED,
                           "target_initial_gradient_ratio": TARGET_RATIO, "adjustment_split": "train"},
            "evaluation": {"settings": historical["evaluation"]["settings"], "reset": "natural", "physics": "nominal",
                           "stochastic_seed_source": "episode_seed", "main_seeds": evaluation.PANELS["main"],
                           "new": 80, "reused": 120, "reused_sha256": {r["id"]: evaluation.episode_digest(r) for r in reused}}}
    if len(reused) != 120 or len(plan["evaluation"]["reused_sha256"]) != 120:
        raise ValueError("A avaliação deve reaproveitar 120 partidas distintas do painel principal")
    return origin, json_value(plan), reused


def training_binding(plan):
    return evaluation.episode_digest(plan)


def verified_preparation(plan):
    proof = read_json(PROOF)
    if (proof["status"] != "completed" or proof["binding_sha256"] != training_binding(plan)
            or not proof["source_hashes_unchanged"] or proof["decisions"] > 8192 or not all(proof["checks"].values())):
        raise ValueError("A preparação não corresponde ao plano ou não satisfez os testes")
    coefficient = proof["calibration"]["coefficient"]
    if not isfinite(coefficient) or coefficient <= 0:
        raise ValueError("A intensidade supervisionada congelada é inválida")
    return {**plan, "preparation_sha256": _file_digest(PROOF),
            "arms": {arm: {**config, "coefficient": coefficient} for arm, config in plan["arms"].items()}}


def verify_sources(sources, poll):
    for path, expected in sources.items():
        poll()
        if _file_digest(Path(path)) != expected:
            raise ValueError(f"Origem alterada: {path}")


def run_arm(run, arm, origin, plan, digest, thermal, show, *, batch_for, log_type=PreferenceLog):
    intervention = plan["arms"][arm]
    observer = partial(PreferenceObserver, batch_for=batch_for, stream=intervention["stream"],
                       coefficient=intervention["coefficient"])
    train_arm(run, arm, origin, plan, digest, thermal, show, observer_type=observer, log_type=log_type)


def training_chain(root, arm, plan, digest, poll, *, complete=False):
    run = root / arm
    chain = verified_checkpoints(run, arm, plan, digest, poll)
    if chain:
        _, mark = chain[-1]
        prefix = read_update_prefix(run / "updates.jsonl", mark, plan)
        if mark["rollout"] and mark["first_rollout"] != plan["controls"][arm]["first_rollout"]:
            raise ValueError(f"A primeira coleta desvia do controle de {arm}")
        for line in prefix.splitlines():
            preference = json.loads(line)["counterfactual_preference"]
            if (preference["coefficient"] != plan["arms"][arm]["coefficient"] or preference["split"] != "train"
                    or tuple(s["minibatch"] for s in preference["steps"]) != MINIBATCHES):
                raise ValueError(f"Instrumentação divergente da intervenção em {arm}")
    if complete:
        status = read_status(run)
        if (not chain or mark["rollout"] != ROLLOUTS or status["status"] != "completed"
                or status["stop_reason"] != "transition_budget" or status["latest"] != mark["reference"]):
            raise ValueError(f"Conclua {arm} antes da avaliação")
    return chain
