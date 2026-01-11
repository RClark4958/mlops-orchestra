import logging
import sys
from datetime import datetime
from typing import Optional


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        file_handler = logging.FileHandler(log_file)
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        datefmt=date_format,
        handlers=handlers
    )

    logger = logging.getLogger("MLOpsAgents")
    logger.info(f"Logging initialized at {level} level")

    if log_file:
        logger.info(f"Logging to file: {log_file}")

    return logger


class AgentLogger:
    def __init__(self, agent_name: str):
        self.logger = logging.getLogger(f"MLOpsAgents.{agent_name}")

    def log_task_start(self, task_name: str, parameters: dict):
        self.logger.info(f"Starting task: {task_name}")
        self.logger.debug(f"Task parameters: {parameters}")

    def log_task_complete(self, task_name: str, result: dict):
        self.logger.info(f"Completed task: {task_name}")
        self.logger.debug(f"Task result: {result}")

    def log_task_error(self, task_name: str, error: Exception):
        self.logger.error(f"Error in task {task_name}: {str(error)}", exc_info=True)

    def log_metric(self, metric_name: str, value: float):
        self.logger.info(f"Metric - {metric_name}: {value}")

    def log_workflow_event(self, event_type: str, details: dict):
        self.logger.info(f"Workflow event - {event_type}: {details}")