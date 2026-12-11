"""Train and export the 14-DoF Residual DCM Locomotion ONNX policy on CPU."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from description.generator import REPO_ROOT
from learning.residual_env import ResidualEnvConfig
from learning.vec_ppo import VecPPOConfig, VecResidualPPOTrainer, export_residual_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OpenBiped 14-DoF Residual Locomotion ONNX policy")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "openbiped_residual_walk.onnx",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    trainer = VecResidualPPOTrainer(
        env_cfg=ResidualEnvConfig(episode_duration_s=5.0, domain_rand=True),
        ppo_cfg=VecPPOConfig(
            seed=args.seed,
            num_workers=args.workers,
            steps_per_worker=args.steps,
            num_updates=args.updates,
        ),
    )
    res = trainer.train()
    onnx_path = export_residual_onnx(trainer, args.out)
    elapsed = time.perf_counter() - t0
    print(
        f"Residual PPO trained in {elapsed:.1f}s ({res['updates']} updates, "
        f"final_step_reward={res['final_step_reward']:.3f}) -> {onnx_path}"
    )


if __name__ == "__main__":
    main()
