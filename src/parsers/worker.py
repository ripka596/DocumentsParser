import subprocess, os, signal

processes = {}

def get_parser_process(name: str, INTERPRETATOR, RUNNER, cwd=None):
    """Фоновый процесс парсера"""

    proc = processes.get(name)
    if proc is None or proc.poll() is not None:

        proc = subprocess.Popen(
            [str(INTERPRETATOR), "-u", str(RUNNER)],
            cwd = str(cwd) if cwd else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            start_new_session=True
        )

        ready = False
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            if "__READY__" in line:
                ready = True
                break

        if not ready:
            proc.wait()
            raise RuntimeError(f"Парсер {name} не запустился")

        processes[name] = proc
    return proc


def unload_parser(name: str):
    """Выгрузка парсера и очистка видеопамяти"""
    proc = processes.pop(name, None)
    if proc is None:
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
        
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()

    except ProcessLookupError:
        proc.wait()

    print(f"{name} выгружен из видеопамяти", flush=True)
