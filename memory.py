"""
ALPHA MEMORY — настоящая память системы (база данных SQLite).
Хранит каждую проверенную гипотезу и её вердикт МЕЖДУ запусками.
Главная задача: не давать системе заново исследовать уже отвергнутые идеи.
"""
import sqlite3
from datetime import datetime

DB_PATH = "data/alpha_memory.db"

def signal_id(signal):
    """Уникальный ID гипотезы из её содержимого. Одинаковый сигнал -> одинаковый ID."""
    return f"{signal['feature']}|{signal['op']}|{signal['threshold']}"

def connect():
    """Открывает базу и создаёт таблицу, если её ещё нет."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            signal_id   TEXT PRIMARY KEY,   -- уникальный ключ: дубликаты невозможны
            feature     TEXT,
            op          TEXT,
            threshold   REAL,
            is_sharpe   REAL,
            oos_sharpe  REAL,
            survived    INTEGER,            -- 1 = выжила, 0 = ложная альфа
            tested_at   TEXT                -- когда проверяли
        )
    """)
    conn.commit()
    return conn

def already_tested(conn, signal):
    """Эта гипотеза уже есть в памяти? (быстрая проверка по ID)"""
    cur = conn.execute("SELECT 1 FROM experiments WHERE signal_id = ?", (signal_id(signal),))
    return cur.fetchone() is not None

def record(conn, signal, is_sharpe, oos_sharpe, survived):
    """Записать вердикт. INSERT OR REPLACE = если ID уже есть, обновим."""
    conn.execute("""
        INSERT OR REPLACE INTO experiments
        (signal_id, feature, op, threshold, is_sharpe, oos_sharpe, survived, tested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (signal_id(signal), signal["feature"], signal["op"], float(signal["threshold"]),
          float(is_sharpe), float(oos_sharpe), int(survived),
          datetime.now().isoformat(timespec="seconds")))
    conn.commit()

def get_verdict(conn, signal):
    """Вернуть сохранённый вердикт по гипотезе или None, если её не проверяли."""
    cur = conn.execute(
        "SELECT is_sharpe, oos_sharpe, survived FROM experiments WHERE signal_id = ?",
        (signal_id(signal),))
    return cur.fetchone()

def all_experiments(conn):
    """Все проверенные гипотезы с вердиктами — чтобы показать агенту его прошлый опыт."""
    cur = conn.execute("""
        SELECT feature, op, threshold, is_sharpe, oos_sharpe, survived
        FROM experiments ORDER BY oos_sharpe DESC
    """)
    return cur.fetchall()

def stats(conn):
    """Сводка по всей памяти."""
    cur = conn.execute("SELECT COUNT(*), SUM(survived) FROM experiments")
    total, survived = cur.fetchone()
    return {"total": total or 0, "survived": survived or 0}

def survivors(conn):
    """Список выживших гипотез."""
    cur = conn.execute("""
        SELECT feature, op, threshold, is_sharpe, oos_sharpe
        FROM experiments WHERE survived = 1
        ORDER BY oos_sharpe DESC
    """)
    return cur.fetchall()
