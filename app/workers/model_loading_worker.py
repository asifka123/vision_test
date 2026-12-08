from .inference_worker import TaskWorker


class ModelLoadingWorker(TaskWorker):
    """Loading includes validation and warm-up, so it can take several seconds."""
