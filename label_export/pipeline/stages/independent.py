"""Dispatch per-hand and per-camera fitting jobs in input order."""
import multiprocessing
import time
from contextlib import contextmanager
from itertools import starmap


def configure_worker():
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False


def parallel_hands_available():
    import torch

    if not torch.cuda.is_available():
        return True
    free, total = torch.cuda.mem_get_info()
    # On the shared GPU, the measured external training allocation grew by 9 GiB
    # between batches. Keep one CUDA solver when most of the device is occupied.
    enough_room = free >= max(total // 2, 4 * 1024**3)
    print(f'[parallel fit] CUDA free {free // 1024**2}/{total // 1024**2} MiB, '
          f'hand workers {2 if enough_room else 1}', flush=True)
    return enough_room


def run_task(function, arguments):
    started = time.monotonic()
    result = function(*arguments)
    print(f'[parallel fit] {function.__module__}.{function.__name__} '
          f'{arguments[1]} {time.monotonic()-started:.3f} s', flush=True)
    return result


@contextmanager
def task_pool(enabled, count):
    if not enabled or count < 2:
        yield lambda function, tasks: list(starmap(function, tasks))
        return
    with multiprocessing.get_context('spawn').Pool(count, initializer=configure_worker) as pool:
        def run_ordered(function, tasks):
            return pool.starmap(run_task, [(function, arguments) for arguments in tasks])
        yield run_ordered
