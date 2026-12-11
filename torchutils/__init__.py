import os
import sys
import argparse

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter

from .distributed import init, is_master
from .log import get_logger, LogExceptionHook, create_code_snapshot
from .common import DummyClass


__version__ = "v0.1.2-alpha0"

__all__ = [
    "logger",
    "summary_writer",
    "output_directory"
]


def get_args(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output_directory", type=str, default=None)
    args, _ = parser.parse_known_args(argv)
    return args


# automatically detect environment variables to initilize distributed mode
init()
# parse command line args
args = get_args(sys.argv)
output_directory = args.output_directory

# If no output_directory is provided, fall back to no-op logger/writer.
if is_master() and output_directory is not None:
    os.makedirs(output_directory, exist_ok=True)
    logger = get_logger("project", output_directory, "log.txt")
    sys.excepthook = LogExceptionHook(logger)
    create_code_snapshot("code", [".py", ".yaml"], ".", output_directory)
    summary_writer = SummaryWriter(output_directory)
else:
    logger = DummyClass()
    summary_writer = DummyClass()
