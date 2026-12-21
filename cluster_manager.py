class ClusterStateManager:
    """No-op SLURM preemption manager for local / Docker execution."""

    def should_exit(self) -> bool:
        return False

    def requeue(self) -> None:
        pass
