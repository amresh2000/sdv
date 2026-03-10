"""Background pipeline execution with progress tracking via queue."""

import queue
import logging
import threading
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root before any AWS calls
load_dotenv(Path(__file__).parent.parent / ".env")

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

AWS_REGION = "us-east-1"
MODEL_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"

# Stage detection keywords (matched against log messages)
STAGE_KEYWORDS = {
    1: "Stage 1:",
    2: "Stage 2:",
    3: "Stage 3:",
    4: "Stage 4:",
    5: "Stage 5:",
    6: "Stage 6:",
    7: "Stage 7:",
    8: "Stage 8:",
}


class QueueLogHandler(logging.Handler):
    """Log handler that pushes stage events into a queue."""

    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q

    def emit(self, record: logging.LogRecord):
        msg = self.format(record)
        for stage_num, keyword in STAGE_KEYWORDS.items():
            if keyword in msg:
                self.q.put({"type": "stage", "stage": stage_num})
                break


def run_pipeline(df, business_rules, num_rows, seed, id_regex_hints, save_artifacts, q: queue.Queue):
    """Run the pipeline in a background thread, posting events to q."""
    try:
        # Re-load .env inside thread to ensure env vars are set before boto3 init
        load_dotenv(Path(__file__).parent.parent / ".env", override=True)

        from sdv_pipeline.core.pipeline import SyntheticDataPipeline

        # Attach queue log handler to the sdv_pipeline logger
        logger = logging.getLogger("sdv_pipeline")
        logger.setLevel(logging.INFO)
        handler = QueueLogHandler(q)
        handler.setFormatter(logging.Formatter("%(name)s - %(message)s"))
        logger.addHandler(handler)

        pipeline = SyntheticDataPipeline(
            region=AWS_REGION,
            model_id=MODEL_ID,
            seed=seed,
            artifacts_dir="pipeline_artifacts",
        )

        result = pipeline.generate_synthetic_data(
            training_data=df,
            business_rules=business_rules,
            num_samples=num_rows,
            id_regex_hints=id_regex_hints,
            save_artifacts=save_artifacts,
        )

        logger.removeHandler(handler)
        q.put({"type": "result", "data": result})

    except Exception as e:
        q.put({"type": "error", "message": str(e)})


def start_pipeline(df, business_rules, num_rows, seed, id_regex_hints, save_artifacts):
    """Start pipeline in daemon thread, return the queue."""
    q = queue.Queue()
    t = threading.Thread(
        target=run_pipeline,
        args=(df, business_rules, num_rows, seed, id_regex_hints, save_artifacts, q),
        daemon=True,
    )
    t.start()
    return q


def drain_queue(q: queue.Queue):
    """Drain all pending events from queue. Returns list of events."""
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break
    return events
