"""G-Skill trainer integration kept separate from the GraphGPO recipe."""


def activate_g_skill_behavior():
    """Install G-Skill-only behavior in this dedicated Ray actor."""
    from recipe.GraphGPO import graphgpo_ray_trainer
    from recipe.g_skill.reward import apply_invalid_action_penalty
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer as VerlRayPPOTrainer

    graphgpo_ray_trainer.apply_invalid_action_penalty = apply_invalid_action_penalty
    # Keep the official GraphGPO recipe untouched. G-Skill evaluations still
    # need verl-agent's episode/metric artifact writer for reproducible main
    # table aggregation, so install that validation implementation only in the
    # G-Skill process.
    graphgpo_ray_trainer.RayPPOTrainer._validate = VerlRayPPOTrainer._validate
