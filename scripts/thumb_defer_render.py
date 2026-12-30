"""Use a single EGL context across independent spawned plants, with no image reuse."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing.connection import wait

_link = _identity = None


def _receive(link):
    if not link.poll(120):
        raise RuntimeError("camera failed to respond")
    valid, value = link.recv()
    if not valid:
        raise RuntimeError(f"camera refused observation: {value}")
    return value


def checked():
    if _link is None:
        from thumb_room_census import camera_check

        return camera_check()
    return _identity


def image(q, seed):
    if _link is None:
        from thumb_pause_data import visual

        return visual(q, seed)
    _link.send((q, seed))
    return _receive(_link)


def _serve(control, links):
    from thumb_pause_data import visual
    from thumb_room_census import camera_check

    try:
        info = camera_check()
    except RuntimeError as error:
        control.send((False, repr(error)))
        return
    control.send((True, info))
    count = 0
    failure = None
    while True:
        for conn in wait([control, *links]):
            if conn == control:
                return
            try:
                q, seed = conn.recv()
            except EOFError:
                links.remove(conn)
                continue
            if failure is None:
                try:
                    if count and count % 400 == 0:
                        camera_check.cache_clear()
                        if camera_check() != info:
                            raise RuntimeError("renderer changed during replay")
                    pixels = visual(q, seed)
                    count += 1
                except RuntimeError as error:
                    failure = repr(error)
            # Refuse all subsequent observations after a failed reference.
            conn.send((failure is None, pixels if failure is None else failure))


def _bind(clients, next_id, info):
    import thumb_relook_online

    global _identity, _link
    with next_id.get_lock():
        index = next_id.value
        next_id.value += 1
    _link, _identity = clients[index], info
    for i, client in enumerate(clients):
        if i != index:
            client.close()
    # This process handles one plant at a time. Its primary exposure and
    # supplemental exposure now travel through the same private pipe.
    thumb_relook_online.visual = image


@contextmanager
def shared_pool(n):
    if n < 1:
        raise ValueError("at least one plant required")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    clients, servers = zip(*(ctx.Pipe() for _ in range(n)), strict=True)
    camera = ctx.Process(target=_serve, args=(child, list(servers)))
    camera.start()
    child.close()
    for end in servers:
        end.close()
    try:
        info = _receive(parent)
        with ProcessPoolExecutor(
            n,
            mp_context=ctx,
            initializer=_bind,
            initargs=(clients, ctx.Value("i", 0), info),
        ) as workers:
            yield workers
    finally:
        parent.close()
        for end in clients:
            end.close()
        camera.join(timeout=30)
        if camera.is_alive():
            camera.terminate()
            camera.join()
            raise RuntimeError("renderer shutdown timed out")
    if camera.exitcode:
        raise RuntimeError(f"renderer exited with code {camera.exitcode}")


def identical(previous, actual):
    rendered = {k: str(v) if v is not None else "" for k, v in actual.items()}
    if rendered != previous:
        fields = [
            k
            for k in previous.keys() | rendered.keys()
            if previous.get(k) != rendered.get(k)
        ]
        raise ValueError(
            f"independent replay differs at {actual['seed']}/{actual['sub']}: {fields}"
        )
