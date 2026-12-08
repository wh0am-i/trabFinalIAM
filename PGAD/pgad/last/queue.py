"""Durable trial queue. Workers write fold artifacts; only the coordinator writes SQLite."""

import json
import sqlite3
from collections import Counter

from ..io import key
from .models import device_for


class Queue:
    def __init__(self, path, recover=True):
        self.db = sqlite3.connect(path,timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS trials (
                id TEXT PRIMARY KEY, task TEXT, phase TEXT, device TEXT, spec TEXT,
                seed INTEGER, protocol TEXT, priority INTEGER, state TEXT, score REAL,
                result TEXT, error TEXT, elapsed REAL
            );
            CREATE INDEX IF NOT EXISTS by_state ON trials(phase,state,device,priority);
            CREATE TABLE IF NOT EXISTS stages (phase TEXT PRIMARY KEY, state TEXT);
        """)
        if recover:
            self.db.execute("UPDATE trials SET state='pending' WHERE state='running'")
            self.db.commit()

    def stage(self, phase, state=None):
        if state:
            self.db.execute("INSERT OR REPLACE INTO stages VALUES (?,?)",(phase,state))
            self.db.commit()
        row = self.db.execute("SELECT state FROM stages WHERE phase=?",(phase,)).fetchone()
        return row[0] if row else None

    def add(self,task,phase,spec,priority,seed=42,protocol="primary"):
        identifier=key(dict(task=task,spec=spec,seed=seed,protocol=protocol))
        device = "oof" if phase=="D" else device_for(spec)
        self.db.execute("""INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)""",
                        (identifier,task,phase,device,json.dumps(spec,sort_keys=True),seed,protocol,priority,"pending"))
        return identifier

    def pop(self, phase, device):
        row=self.db.execute("""SELECT * FROM trials WHERE phase=? AND device=? AND state='pending'
                              ORDER BY priority,id LIMIT 1""",(phase,device)).fetchone()
        if row:
            self.db.execute("UPDATE trials SET state='running' WHERE id=?",(row["id"],))
            self.db.commit()
        return row

    def finish(self,row,state,result,error,elapsed):
        self.db.execute("UPDATE trials SET state=?,score=?,result=?,error=?,elapsed=? WHERE id=?",
                        (state,result["score"] if result else None,json.dumps(result) if result else None,error,elapsed,row["id"]))
        self.db.commit()

    def counts(self,phase=None):
        where=(" WHERE phase=?", (phase,)) if phase else ("",())
        return dict(self.db.execute("SELECT state,count(*) FROM trials"+where[0]+" GROUP BY state",where[1]))

    def candidates(self,task,phases=("A","B","C","D","E","F"),seed=42,protocol="primary",limit=100_000):
        marks=",".join("?" for _ in phases)
        return self.db.execute(f"""SELECT * FROM trials WHERE task=? AND state='complete'
            AND phase IN ({marks}) AND seed=? AND protocol=? ORDER BY score DESC, id LIMIT ?""",
            (task,*phases,seed,protocol,limit)).fetchall()

    def by_id(self,identifier):
        return self.db.execute("SELECT * FROM trials WHERE id=?",(identifier,)).fetchone()

    def expire(self,phase,reason):
        self.db.execute("UPDATE trials SET state='deferred',error=? WHERE phase=? AND state='pending'",(reason,phase))
        self.db.commit()
