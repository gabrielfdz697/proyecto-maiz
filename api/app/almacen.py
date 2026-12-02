"""Historial de diagnósticos en SQLite (un archivo; con Docker se guarda en un volumen)."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone

CAMPOS = ("id", "fecha", "parcela", "dispositivo", "clase", "probabilidad", "concluyente", "modelo", "recibido")


class Almacen:
    def __init__(self, ruta: str):
        self.ruta = ruta
        self._candado = threading.Lock()
        with self._con() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS resultados (
                id INTEGER PRIMARY KEY AUTOINCREMENT, fecha TEXT NOT NULL, parcela TEXT NOT NULL DEFAULT '',
                dispositivo TEXT NOT NULL DEFAULT '', clase TEXT NOT NULL, probabilidad REAL NOT NULL,
                concluyente INTEGER NOT NULL, modelo TEXT NOT NULL DEFAULT '', recibido TEXT NOT NULL)""")
            # id_local + dispositivo evitan duplicados cuando el teléfono reenvía tras un envío diferido
            c.execute("CREATE INDEX IF NOT EXISTS ix_fecha ON resultados(fecha)")

    def _con(self):
        con = sqlite3.connect(self.ruta, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def agregar(self, r: dict) -> dict:
        recibido = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._candado, closing(self._con()) as c, c:
            cur = c.execute(
                "INSERT INTO resultados (fecha,parcela,dispositivo,clase,probabilidad,concluyente,modelo,recibido)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (r["fecha"], r.get("parcela", ""), r.get("dispositivo", ""), r["clase"], r["probabilidad"],
                 int(r["concluyente"]), r.get("modelo", ""), recibido))
            nuevo = cur.lastrowid
        return self.obtener(nuevo)

    def obtener(self, id_: int) -> dict:
        with closing(self._con()) as c:
            f = c.execute("SELECT * FROM resultados WHERE id=?", (id_,)).fetchone()
        return self._dict(f)

    def listar(self, parcela: str | None = None, desde: str | None = None, hasta: str | None = None,
               limite: int = 500) -> list[dict]:
        sql, args = "SELECT * FROM resultados WHERE 1=1", []
        if parcela:
            sql += " AND parcela = ?"; args.append(parcela)
        if desde:
            sql += " AND fecha >= ?"; args.append(desde)
        if hasta:
            sql += " AND fecha <= ?"; args.append(hasta + "￿")   # "2026-12-01" incluye todo ese día
        sql += " ORDER BY fecha DESC, id DESC LIMIT ?"; args.append(limite)
        with closing(self._con()) as c:
            return [self._dict(f) for f in c.execute(sql, args).fetchall()]

    def parcelas(self) -> list[str]:
        with closing(self._con()) as c:
            return [f[0] for f in c.execute("SELECT DISTINCT parcela FROM resultados WHERE parcela<>'' ORDER BY parcela")]

    def total(self) -> int:
        with closing(self._con()) as c:
            return c.execute("SELECT COUNT(*) FROM resultados").fetchone()[0]

    @staticmethod
    def _dict(f) -> dict:
        d = {k: f[k] for k in CAMPOS}
        d["concluyente"] = bool(d["concluyente"])
        return d
