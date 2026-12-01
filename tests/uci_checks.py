"""Scripted UCI checks for a Skyfury release binary (2026-12-01).
Usage: python tests/uci_checks.py path/to/skyfury.exe [path/to/v3-net.npz]
"""
import queue
import subprocess
import sys
import threading
import time

import chess

EXE = sys.argv[1]
V3 = sys.argv[2] if len(sys.argv) > 2 else None
results = []


class Engine:
    def __init__(self):
        self.p = subprocess.Popen([EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, prefix, timeout=10.0):
        lines, end = [], time.time() + timeout
        while time.time() < end:
            try:
                line = self.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                break
            lines.append(line)
            if line.startswith(prefix):
                return line, lines
        return None, lines


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""), flush=True)


def legal(fen, line, allowed=None):
    if not line:
        return False
    mv = line.split()[1]
    b = chess.Board(fen)
    try:
        m = chess.Move.from_uci(mv)
    except ValueError:
        return False
    return m in b.legal_moves and (allowed is None or mv in allowed)


START = chess.STARTING_FEN
MID = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9"
e = Engine()
e.send("uci")
line, lines = e.until("uciok")
check("uci -> uciok", line == "uciok")
check("id name Skyfury 2.0", any(l.startswith("id name Skyfury 2.0") for l in lines))
for opt in ("EvalFile", "Hash", "Move Overhead"):
    check(f"option {opt} listed", any(l.startswith(f"option name {opt} ") for l in lines))
e.send("isready")
check("isready -> readyok", e.until("readyok")[0] == "readyok")

e.send("ucinewgame"); e.send("position startpos"); e.send("go depth 10")
check("go depth 10 legal", legal(START, e.until("bestmove", 20)[0]))
b = chess.Board(); b.push_san("e4"); b.push_san("e5")
e.send("position startpos moves e2e4 e7e5"); e.send("go nodes 20000")
check("startpos moves + go nodes legal", legal(b.fen(), e.until("bestmove", 20)[0]))
e.send(f"position fen {MID}"); t = time.time(); e.send("go movetime 300")
line = e.until("bestmove", 5)[0]; dt = time.time() - t
check("go movetime 300 legal and on time", legal(MID, line) and dt < 0.8, f"{dt:.2f}s")
t = time.time(); e.send("go wtime 1000 btime 1000 winc 10 binc 10")
line = e.until("bestmove", 5)[0]; dt = time.time() - t
check("short clock legal and fast", legal(MID, line) and dt < 0.4, f"{dt:.2f}s")
e.send("go infinite"); time.sleep(0.5); e.send("stop")
check("go infinite + stop", legal(MID, e.until("bestmove", 5)[0]))
e.send("position startpos"); e.send("go depth 8 searchmoves a2a3 b2b4")
check("searchmoves respected", legal(START, e.until("bestmove", 20)[0], {"a2a3", "b2b4"}))
e.send(f"position fen {MID}"); e.send("go ponder wtime 5000 btime 5000"); time.sleep(0.3); e.send("ponderhit")
check("ponder + ponderhit", legal(MID, e.until("bestmove", 10)[0]))
M1 = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
e.send(f"position fen {M1}"); e.send("go depth 6")
line, lines = e.until("bestmove", 10)
check("finds mate in 1 (Ra8#)", line and line.split()[1] == "a1a8" and any("mate 1" in l for l in lines))
PROMO = "8/P6k/8/8/8/8/6K1/8 w - - 0 1"
e.send(f"position fen {PROMO}"); e.send("go depth 8 searchmoves a7a8q a7a8n")  # any move wins here; test the format
line = e.until("bestmove", 10)[0]
check("promotion move lowercase", line and line.split()[1] == "a7a8q", line)
MATED = "R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"
e.send(f"position fen {MATED}"); e.send("go depth 4")
line = e.until("bestmove", 5)[0]
check("checkmated side answers bestmove", line is not None and line.split()[1] in ("0000", "(none)"), line)
for h in (1, 1024, 64):
    e.send(f"setoption name Hash value {h}"); e.send("isready")
    check(f"Hash {h}", e.until("readyok")[0] == "readyok")
e.send("setoption name Move Overhead value 50"); e.send("isready")
check("Move Overhead 50", e.until("readyok")[0] == "readyok")
e.send("position startpos"); e.send("eval")
embedded = e.until("eval ")[0]
if V3:
    e.send(f"setoption name EvalFile value {V3}"); e.send("isready"); e.until("readyok")
    e.send("eval"); v3 = e.until("eval ")[0]
    check("EvalFile v3 net loads (eval differs)", v3 is not None and v3 != embedded, f"{embedded} | {v3}")
    e.send("go depth 8")
    check("search with v3 net legal", legal(START, e.until("bestmove", 20)[0]))
e.send("setoption name EvalFile value <empty>"); e.send("isready"); e.until("readyok"); e.send("eval")
check("EvalFile <empty> returns to embedded net", e.until("eval ")[0] == embedded)
e.send("setoption name EvalFile value nonexistent_net.npz"); e.send("isready")
line, lines = e.until("readyok", 10)
check("bad EvalFile reported, engine alive", line == "readyok" and any("info string" in l for l in lines))
e.send("go depth 6")
check("search after bad EvalFile legal", legal(START, e.until("bestmove", 20)[0]))
e.send("quit")
try:
    rc = e.p.wait(timeout=3)
except subprocess.TimeoutExpired:
    rc = None
check("quit exits with code 0", rc == 0, str(rc))
n_pass = sum(ok for _, ok in results)
print(f"\n{n_pass}/{len(results)} checks passed")
sys.exit(0 if n_pass == len(results) else 1)
