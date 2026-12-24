import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from weakref import WeakValueDictionary


@lru_cache(maxsize=None)
def get_tool_executor(tool_name: str, workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"hisearch-{tool_name}")


# Tool instances may be created per rollout. Share the admission limit across
# instances on this worker loop. Gates disappear after their last user exits.
_shell_gates = WeakValueDictionary()


async def run_shell(executor: ThreadPoolExecutor, workers: int, function):
    """Wait asynchronously before submitting work to the unbounded thread pool."""
    loop = asyncio.get_running_loop()
    gate = _shell_gates.setdefault((loop, executor), asyncio.BoundedSemaphore(workers))
    started = time.monotonic()
    await gate.acquire()
    waited = time.monotonic() - started
    try:
        future = loop.run_in_executor(executor, function)
    except BaseException:
        gate.release()
        raise
    # Cancellation of a rollout cannot stop a running thread. Keep its slot
    # until the real work finishes, including on timeout or exception.
    future.add_done_callback(lambda _: gate.release())
    return await asyncio.shield(future), waited


# One microbatch queue per rollout event loop and executor. Only full-corpus
# reads are shared. The per-session candidate files never enter this queue.
_shell_batches = WeakValueDictionary()


class _ShellBatches:
    def __init__(self, executor, workers):
        self.executor = executor
        self.workers = workers
        self.capacity = asyncio.BoundedSemaphore(2 * workers)
        self.pending = []
        self.inflight = {}
        self.timer = None
        self.tasks = set()

    async def submit(self, key, function):
        started = time.monotonic()
        shared = self.inflight.get(key)
        follower = shared is not None
        if shared is None:
            await self.capacity.acquire()
            # A peer might have inserted this key while we waited for space.
            shared = self.inflight.get(key)
            if shared is None:
                loop = asyncio.get_running_loop()
                shared = loop.create_future()
                self.inflight[key] = shared
                self.pending.append((key, function, shared))
                if len(self.pending) == self.workers:
                    self._flush()
                elif self.timer is None:
                    self.timer = loop.call_later(0.002, self._flush)
            else:
                self.capacity.release()
                follower = True
        # Cancellation of one trajectory must not cancel another trajectory's read.
        result, admitted_at, batch_size = await asyncio.shield(shared)
        return result, max(0.0, admitted_at - started), batch_size, follower

    def _flush(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        batch, self.pending = self.pending, []
        for key, function, future in batch:
            task = asyncio.create_task(self._execute(key, function, future, len(batch)))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

    async def _execute(self, key, function, future, batch_size):
        try:
            start = time.monotonic()
            value, waited = await run_shell(self.executor, self.workers, function)
            future.set_result((value, start + waited, batch_size))
        except asyncio.CancelledError:
            future.cancel()
            raise
        except Exception as exc:
            future.set_exception(exc)
            future.exception()  # All clients may have cancelled while a read was running.
        finally:
            self.inflight.pop(key)
            self.capacity.release()


async def run_batched_shell(executor, workers, key, function):
    group = (asyncio.get_running_loop(), executor, workers)
    batches = _shell_batches.get(group)
    if batches is None:
        batches = _ShellBatches(executor, workers)
        _shell_batches[group] = batches
    return await batches.submit(key, function)
