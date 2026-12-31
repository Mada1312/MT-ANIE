"""Optional cooperative SQLite scan deadlines for single-threaded Memory."""
import sqlite3
import time

from .memory import Memory


class QueryStopped(TimeoutError):
    """Search ended before complete evidence selection; no partial result."""


class LimitedMemory(Memory):
    def search(self, access, query, *, deadline=None, cancelled=None):
        """Deadline is absolute time.monotonic(); cancelled is a nonblocking predicate."""
        db = self._store.db
        stopped = False

        def halt():
            nonlocal stopped
            if stopped:
                return 0  # permit transaction cleanup after the interrupt
            stopped = bool((deadline is not None and time.monotonic() >= deadline)
                           or (cancelled is not None and cancelled()))
            return int(stopped)

        if halt():
            raise QueryStopped("query limit reached")
        db.set_progress_handler(halt, 512)
        try:
            result = super().search(access, query)
            if halt():
                raise QueryStopped("query limit reached")
            return result
        except sqlite3.OperationalError as error:
            if stopped and getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise QueryStopped("query limit reached") from error
            raise
        finally:
            db.set_progress_handler(None, 0)
