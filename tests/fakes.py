"""In-memory stand-ins for Redis and a psycopg connection."""

from __future__ import annotations


import fakeredis


class FakeRedis(fakeredis.FakeRedis):
    def __init__(self):
        super().__init__(decode_responses=True)


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        if self.conn.fail:
            raise RuntimeError("boom postgresql://user:hunter2@db.example:5432/x password=hunter2")
        self.conn.calls.append((" ".join(str(sql).split()), params))


class FakeConn:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True
