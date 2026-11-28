import contextlib
import hashlib
import json
import os
import signal
import sys
import time
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
PAUSE = "pause.requested"


class Paused(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with tmp.open("wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        for retry in range(8):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if retry == 7:
                    raise
                time.sleep(0.05 * (retry + 1))
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    write_atomic(path, lambda stream: stream.write(payload))


@contextlib.contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("이 출력 폴더에 실행 중인 작업이 있습니다.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("이 출력 폴더에 실행 중인 작업이 있습니다.") from exc
        yield


class Progress:
    def __init__(self, root, step, position, total_steps):
        self.root = root
        self.step = step
        self.position = position
        self.total_steps = total_steps
        self.started = datetime.now(KST)
        self.clock = time.monotonic()
        self.last_emit = None
        self.pace_start = None
        self.pace_count = 0
        self.done = 0
        self.total = 1
        self.detail = ""
        self.interrupted = False

    def interrupt(self, *_):
        self.interrupted = True

    def __enter__(self):
        self.previous_handler = signal.signal(signal.SIGINT, self.interrupt)
        self.emit(status="running", force=True)
        return self

    def __exit__(self, exc_type, exc, _):
        signal.signal(signal.SIGINT, self.previous_handler)
        status = "complete" if exc_type is None else ("paused" if issubclass(exc_type, Paused) else "failed")
        if status == "complete":
            self.done = self.total
        self.emit(status=status, force=True, error=str(exc) if status == "failed" else None)

    def check(self):
        if self.interrupted or (self.root / PAUSE).exists():
            raise Paused("저장 지점에서 일시정지했습니다.")

    def update(self, done, total, detail="", *, measure=True, force=False):
        if self.pace_start is None or self.total != total:
            self.pace_start = time.monotonic()
            self.pace_count = done
        if not measure:
            self.pace_start = time.monotonic()
            self.pace_count = done
        self.done, self.total, self.detail = done, total, detail
        self.emit(force=force)

    def emit(self, status="running", force=False, error=None):
        now = datetime.now(KST)
        clock = time.monotonic()
        if not force and self.last_emit is not None and clock - self.last_emit < 1:
            return
        self.last_emit = clock
        percent = (100 * self.done / self.total) if self.total else (100 if status == "complete" else 0)
        measured = self.done - self.pace_count
        eta = None
        remaining = None
        if status == "running" and self.pace_start is not None and measured > 0 and self.total > self.done:
            remaining = (self.total - self.done) * (clock - self.pace_start) / measured
            eta = now + timedelta(seconds=remaining)
        if status == "complete":
            eta = now
            remaining = 0
        state = {
            "stage": self.step, "stage_number": self.position, "stage_count": self.total_steps,
            "status": status, "done": self.done, "total": self.total, "percent": round(percent, 2),
            "started_kst": self.started.isoformat(timespec="seconds"), "current_kst": now.isoformat(timespec="seconds"),
            "elapsed_seconds": round(clock - self.clock, 1),
            "remaining_seconds": round(remaining, 1) if remaining is not None else None,
            "estimated_finish_kst": eta.isoformat(timespec="seconds") if eta else None,
            "detail": self.detail, "error": error,
        }
        write_json(self.root / "progress.json", state)
        fill = int(percent // 5)
        bar = "#" * fill + "-" * (20 - fill)
        finish = eta.strftime("%m-%d %H:%M:%S") if eta else ("산정 중" if status == "running" else "—")
        label = {"running": "진행", "complete": "완료", "paused": "일시정지", "failed": "실패"}[status]
        line = (f"[{self.position}/{self.total_steps} {self.step}] [{bar}] {percent:6.2f}% "
                f"{self.done}/{self.total} | 현재 {now:%m-%d %H:%M:%S} | 완료 {finish} KST "
                f"| 경과 {timedelta(seconds=int(clock - self.clock))} | {label} {self.detail}").ljust(130)
        tty = sys.stdout.isatty()
        print(("\r" if tty else "") + line, end="" if tty and status == "running" else "\n", flush=True)
        if error:
            print(error, flush=True)
