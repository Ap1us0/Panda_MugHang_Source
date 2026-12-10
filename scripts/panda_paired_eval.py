"""Enumerate a MugHang reset bank and preserve paired episode keys."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from clab.algorithms.inference import load_policy
from clab.contracts import checkpoint_environment
from clab.evaluation.episodes import complete_episodes, isolated_rng, summarize_episodes
from clab.observations.state import pose
from clab.tasks import rigid_resets
from clab.tasks.mug_hang.mdp import contact_found, handle_geometry
from clab.tasks.mug_hang.props import BRANCH_LENGTH, MUG_GRASP_POINT
from clab.tasks.mug_hang.resets import ResetFromBank, snapshot
from clab.tasks.registry import load_task


class EnumerationReset(ResetFromBank):
    """Use one specified row per world on the first reset of a paired batch."""

    layout: tuple[tuple[int, int], ...] = ()

    def __call__(self, env, env_ids, path, reaching_only=False):
        if not self.layout:
            return super().__call__(env, env_ids, path, reaching_only)
        indices = rigid_resets._indices(env, env_ids).long()
        if len(indices) != env.num_envs or not torch.equal(
            indices, torch.arange(env.num_envs, device=env.device)
        ):
            raise ValueError("Enumeration requires a full initial reset in world order")
        self.spec.robot.validate_env(env)
        self._validated = True
        cursor = 0
        for category, count in self.layout:
            states = self.states[self.spec.reset_types[category]]
            batch = indices[cursor : cursor + count]
            self.task_id[batch] = category
            rigid_resets.write_states(env, states, self.spec, batch)
            cursor += count
        self.layout = ()


def array_digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class EpisodeAudit:
    def __init__(self, env, policy, release_gate, measure_free_start):
        self.env = env
        self.policy = policy
        self.release_gate = release_gate
        self.measure_free_start = measure_free_start

    def on_reset(self, env, *, count, seed):
        self.hashes = {
            "initial": array_digest(snapshot(env).values()),
            "physics": array_digest(
                (env.sim.model.body_mass, env.sim.model.body_inertia, env.sim.model.geom_friction)
            ),
        }
        mug, _ = pose(env, "mug")
        self.initial_mug = mug.clone()
        self.active = torch.ones(count, dtype=torch.bool, device=env.device)
        self.armed = torch.zeros_like(self.active)
        self.first_open = torch.zeros_like(self.active)
        self.streak = torch.zeros(count, dtype=torch.int32, device=env.device)
        self.blocked = torch.zeros_like(self.streak)
        self.lifted = torch.zeros_like(self.active)
        self.tick = 0
        if self.measure_free_start:
            self.site = env.sim.mj_model.site("robot/grasp_point").id
            self.fingers = env.scene["robot"].find_joints(["finger_joint1", "finger_joint2"])[0]
            self.rim = torch.tensor(MUG_GRASP_POINT, device=env.device).expand_as(mug)
            self.minimum = torch.full_like(mug[:, 0], torch.inf)
            self.open_near = torch.zeros_like(self.active)
            self.pushed = torch.zeros_like(self.active)

    def __call__(self, observations):
        env = self.env
        action = self.policy(observations)
        mug, mug_quat = pose(env, "mug")
        delta = mug - self.initial_mug
        contact = contact_found(env, "left_finger_contact") & contact_found(
            env, "right_finger_contact"
        )
        self.lifted |= self.active & contact & (delta[:, 2] > 0.03)

        if self.measure_free_start:
            if self.tick == 0:
                self.first_closed = (action[:, 6] < 0).clone()
            tip = env.sim.data.site_xpos[:, self.site]
            distance = (tip - mug - quat_apply(mug_quat, self.rim)).norm(dim=-1)
            opening = env.scene["robot"].data.joint_pos[:, self.fingers].mean(dim=-1)
            self.minimum = torch.where(
                self.active, torch.minimum(self.minimum, distance), self.minimum
            )
            self.open_near |= self.active & (distance < 0.04) & (opening > 0.025)
            self.pushed |= self.active & (delta[:, :2].norm(dim=-1) > 0.05)
        self.tick += 1

        if self.release_gate:
            tree, tree_quat = pose(env, "tree")
            gap, projection, alignment = handle_geometry(mug, mug_quat, tree, tree_quat)
            relative = quat_apply_inverse(tree_quat, mug - tree)
            suitable = (
                (gap <= 0.012)
                & (projection >= -0.005)
                & (projection <= BRANCH_LENGTH + 0.005)
                & (alignment >= 0.75)
                & (relative[:, 0].abs() < 0.085)
                & (relative[:, 1].abs() < 0.05)
                & (mug[:, 2] > env.scene.env_origins[:, 2] + 0.11)
            )
            self.armed |= self.lifted
            pending = self.active & self.armed & ~self.first_open
            self.streak = torch.where(pending & suitable, self.streak + 1, 0)
            requested = pending & (action[:, 6] >= 0)
            blocked = requested & (self.streak < 3)
            self.first_open |= requested & ~blocked
            self.blocked += blocked.int()
            action = action.clone()
            action[:, 6] = torch.where(blocked, -1.0, action[:, 6])
        return action

    def after_step(self, env, *, done, **kwargs):
        self.active &= ~done

    def annotate(self, rows):
        lift = self.lifted.tolist()
        blocked = self.blocked.tolist()
        allowed = self.first_open.tolist()
        if self.measure_free_start:
            close = self.first_closed.tolist()
            distance = self.minimum.tolist()
            open_near = self.open_near.tolist()
            pushed = self.pushed.tolist()
        for i, row in enumerate(rows):
            row.update(bilateral_lift_gt_3cm=lift[i], blocked_open_commands=blocked[i])
            if self.release_gate:
                row["gate_allowed_open"] = allowed[i]
            if self.measure_free_start and row["group"] == 0:
                row.update(
                    step0_close=close[i],
                    min_rim_distance_m=distance[i],
                    open_near_rim_4cm=open_near[i],
                    mug_pushed_gt_5cm=pushed[i],
                )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    task = load_task("mug_hang")
    if task.robot.name != "panda":
        raise ValueError("Set CLAB_MUG_HANG_ROBOT=panda")
    bank = args.reset_bank.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    metadata = task.bank_metadata(torch.load(bank, map_location="cpu", weights_only=True))
    categories = args.categories or list(range(len(task.reset_types)))
    if len(set(categories)) != len(categories) or any(
        i not in range(len(task.reset_types)) for i in categories
    ):
        raise ValueError("Categories must be distinct indices in the selected bank profile")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Evaluation seeds must be distinct")
    layout = tuple((i, metadata["counts"][task.reset_types[i]]) for i in categories)
    pairs = [(category, row) for category, count in layout for row in range(count)]
    saved, training_config = checkpoint_environment(checkpoint, args.training_env_config)
    audits, episodes = {}, []
    for seed in args.seeds:
        cfg = task.make_eval_cfg(saved, bank)
        cfg.scene.num_envs, cfg.seed = len(pairs), seed
        cfg.observations["actor"].enable_corruption = False
        cfg.events["reset_from_bank"].func = EnumerationReset
        with isolated_rng(seed):
            env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
        try:
            policy = load_policy(
                env,
                checkpoint,
                algorithm=args.algorithm,
                task=task,
                cuda_graph_mode="plain",
                training_env_config=training_config,
            )
            term = task.reset_term(env)
            term.layout = layout
            if len(categories) == 1:
                term.type_override = categories[0]
            audit = EpisodeAudit(env, policy, args.release_gate, 0 in categories)
            rows = complete_episodes(
                env,
                audit,
                seed=seed,
                group_ids=task.reset_groups,
                success_signal=task.episode_success,
                observer=audit,
            )
            audit.annotate(rows)
            for (category, bank_row), row in zip(pairs, rows, strict=True):
                if row["group"] != category:
                    raise RuntimeError("Bank rows were assigned out of order")
                row.update(seed=seed, bank_row_id=bank_row)
            audits[str(seed)] = audit.hashes
            episodes.extend(rows)
        finally:
            env.close()
        del env, policy, term, audit
        gc.collect()
        torch.cuda.empty_cache()

    if args.reference:
        reference = json.loads(args.reference.read_text())
        keys = ("seed", "group", "bank_row_id")
        actual_keys = [tuple(row[key] for key in keys) for row in episodes]
        reference_keys = [tuple(row[key] for key in keys) for row in reference["episodes"]]
        if audits != reference["audits"] or actual_keys != reference_keys:
            raise ValueError("Reference and candidate do not share paired initial conditions")
    report = {
        "checkpoint": str(checkpoint),
        "reset_bank": str(bank),
        "audits": audits,
        "algorithm": args.algorithm,
        "release_gate": args.release_gate,
        "metrics": summarize_episodes(episodes),
        "episodes": episodes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["metrics"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reset-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("supermimic", "ppo"), default="supermimic")
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 124, 125])
    parser.add_argument("--categories", type=int, nargs="+")
    parser.add_argument("--training-env-config", type=Path)
    parser.add_argument("--reference", type=Path, help="Check row keys and initial/physics hashes")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--release-gate", action="store_true", help="Apply the 12 mm × 3-step gate")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
