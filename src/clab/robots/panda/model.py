"""Franka Emika Panda MuJoCo model as a reusable mjlab entity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

from .description import (
    BASE_X_OFFSET,
    FINGER_ACTUATORS,
    FINGER_BODIES,
    HOME,
    JOINTS,
    ROOT_BODY,
)

MODEL_PATH = Path(__file__).resolve().parent / "assets/panda.xml"
FINGER_COLLISION_MODES = ("source_mesh_convex_hull",)


def rotation_quaternion(matrix) -> tuple[float, ...]:
    """wxyz quaternion of a 3x3 rotation matrix."""
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float).reshape(9))
    return tuple(float(value) for value in quaternion)


def gripper_actuator_contract(model, *, entity_name="robot") -> dict:
    return {
        "force_units": "N per finger",
        "actuators": {
            name: {
                "forcerange": model.actuator_forcerange[
                    model.actuator(f"{entity_name}/{name}").id
                ].tolist(),
                "forcelimited": bool(
                    model.actuator_forcelimited[model.actuator(f"{entity_name}/{name}").id]
                ),
                "ctrlrange": model.actuator_ctrlrange[
                    model.actuator(f"{entity_name}/{name}").id
                ].tolist(),
                "ctrllimited": bool(
                    model.actuator_ctrllimited[model.actuator(f"{entity_name}/{name}").id]
                ),
                "gainprm": model.actuator_gainprm[
                    model.actuator(f"{entity_name}/{name}").id
                ].tolist(),
                "biasprm": model.actuator_biasprm[
                    model.actuator(f"{entity_name}/{name}").id
                ].tolist(),
                "gaintype": int(
                    model.actuator_gaintype[model.actuator(f"{entity_name}/{name}").id]
                ),
                "biastype": int(
                    model.actuator_biastype[model.actuator(f"{entity_name}/{name}").id]
                ),
            }
            for name in FINGER_ACTUATORS
        },
    }


def gripper_contact_contract(model, *, entity_name="robot") -> dict:
    geoms = {}
    for body in FINGER_BODIES:
        body_name = f"{entity_name}/{body}"
        body_id = model.body(body_name).id
        for index in range(model.ngeom):
            if model.geom_bodyid[index] == body_id and (
                model.geom_contype[index] or model.geom_conaffinity[index]
            ):
                geoms[model.geom(index).name] = {
                    "body": body_name,
                    "friction": model.geom_friction[index].tolist(),
                    "priority": int(model.geom_priority[index]),
                    "condim": int(model.geom_condim[index]),
                    "contype": int(model.geom_contype[index]),
                    "conaffinity": int(model.geom_conaffinity[index]),
                }
    return {"friction_order": ["sliding", "torsional", "rolling"], "geoms": geoms}


def finger_collision_contract(mode: str) -> dict:
    if mode not in FINGER_COLLISION_MODES:
        raise ValueError(f"Unknown Panda finger collision geometry: {mode!r}")
    return {"mode": mode, "source_meshes": ["finger_0.obj"]}


def configure_gripper_friction(scene_cfg, coefficient, *, entity_name="robot"):
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("Gripper friction coefficient must be finite and positive")
    entity = scene_cfg.entities[entity_name]
    original_spec_fn = entity.spec_fn

    def updated_spec():
        spec = original_spec_fn()
        for body_name in FINGER_BODIES:
            body = spec.body(body_name)
            for geom in body.geoms:
                if geom.name.endswith("_collision"):
                    geom.friction[0] = float(coefficient)
        return spec

    entity.spec_fn = updated_spec


def robot_spec(*, finger_collision_geometry="source_mesh_convex_hull") -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    for key in list(spec.keys):
        spec.delete(key)
    spec.body(ROOT_BODY).pos[:] = (0.0, 0.0, 0.0)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    return spec


def robot_cfg(
    layout: dict | None = None,
    *,
    finger_collision_geometry: str = "source_mesh_convex_hull",
) -> EntityCfg:
    """Build a fresh Franka Panda entity mounted on the workcell."""
    from mjlab.actuator.xml_actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    def placed_spec():
        spec = robot_spec(finger_collision_geometry=finger_collision_geometry)
        for geom in spec.geoms:
            if geom.name.endswith("_collision"):
                geom.group = 3
        return spec

    pose = np.eye(4) if layout is None else np.asarray(layout["robot"]["T_robot_to_world"]).copy()
    pose[0, 3] += BASE_X_OFFSET
    return EntityCfg(
        spec_fn=placed_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(pose[:3, 3]),
            rot=rotation_quaternion(pose[:3, :3]),
            joint_pos=dict(zip(JOINTS, HOME, strict=True)),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=("joint[1-7]",)),
                XmlActuatorCfg(target_names_expr=("finger_joint[12]",)),
            ),
        ),
    )
