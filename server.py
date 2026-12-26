"""TejasBoard multi-user HTTP server for local use and Render deployment."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse
from http.cookies import SimpleCookie
from dataclasses import dataclass, field
import json
import os
import secrets
import threading
import time
import argparse

import chess
from tejaschess_engine import TejasChessPersonalized

ROOT = Path(__file__).resolve().parent
ENGINE_DEPTH = max(1, min(8, int(os.environ.get("ENGINE_DEPTH", "4"))))
PERSONALITY_WEIGHT = 50.0
LOSS_BUDGET_CP = 300.0
SESSION_TTL_SECONDS = 6 * 60 * 60
MAX_SESSIONS = 2000
MAX_BODY_BYTES = 16 * 1024

BOOK_PATH = ROOT / "tejas_personal_move_book.json"
try:
    USER_MOVE_BOOK = json.loads(BOOK_PATH.read_text(encoding="utf-8"))
except Exception as exc:
    print(f"[startup] Personal move book unavailable: {exc}")
    USER_MOVE_BOOK = {}

# One shared engine/model, serialized searches. Game state is never shared.
engine = TejasChessPersonalized(
    model_path=ROOT / "tejaschess_style_model.joblib",
    personality_weight=PERSONALITY_WEIGHT,
    loss_budget_cp=LOSS_BUDGET_CP,
    candidate_depth=3,
    top_k=20,
    max_candidates=40,
)
engine_lock = threading.Lock()
sessions_lock = threading.RLock()

PIECES = {
    (chess.WHITE, chess.KING): "♔", (chess.WHITE, chess.QUEEN): "♕",
    (chess.WHITE, chess.ROOK): "♖", (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.KNIGHT): "♘", (chess.WHITE, chess.PAWN): "♙",
    (chess.BLACK, chess.KING): "♚", (chess.BLACK, chess.QUEEN): "♛",
    (chess.BLACK, chess.ROOK): "♜", (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.KNIGHT): "♞", (chess.BLACK, chess.PAWN): "♟",
}

@dataclass
class GameSession:
    board: chess.Board = field(default_factory=chess.Board)
    human_color: bool = chess.WHITE
    resigned_by: object = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_seen: float = field(default_factory=time.time)

sessions = {}

def get_session(session_id):
    now = time.time()
    with sessions_lock:
        expired = [sid for sid, s in sessions.items() if now - s.last_seen > SESSION_TTL_SECONDS]
        for sid in expired:
            sessions.pop(sid, None)
        if session_id and session_id in sessions:
            s = sessions[session_id]
            s.last_seen = now
            return session_id, s
        if len(sessions) >= MAX_SESSIONS:
            # Evict the least recently used inactive session.
            oldest = min(sessions, key=lambda sid: sessions[sid].last_seen)
            sessions.pop(oldest, None)
        sid = secrets.token_urlsafe(32)
        s = GameSession()
        sessions[sid] = s
        return sid, s

def status_text(board):
    if board.is_checkmate(): return ("Black" if board.turn else "White") + " wins · checkmate"
    if board.is_stalemate(): return "Draw · stalemate"
    if board.is_insufficient_material(): return "Draw · insufficient material"
    if board.is_seventyfive_moves(): return "Draw · 75-move rule"
    if board.is_fivefold_repetition(): return "Draw · fivefold repetition"
    side = "White" if board.turn else "Black"
    return side + (" to move · check" if board.is_check() else " to move")

MATERIAL_POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

def captured_material(board):
    """Return captured-piece lists and material points, grouped by capturer."""
    replay = chess.Board()
    captured = {"white": {"pieces": [], "points": 0}, "black": {"pieces": [], "points": 0}}
    for move in board.move_stack:
        mover = "white" if replay.turn == chess.WHITE else "black"
        victim = replay.piece_at(move.to_square)
        if replay.is_en_passant(move):
            victim = chess.Piece(chess.PAWN, not replay.turn)
        if victim is not None:
            captured[mover]["pieces"].append(PIECES[(victim.color, victim.piece_type)])
            captured[mover]["points"] += MATERIAL_POINTS.get(victim.piece_type, 0)
        replay.push(move)
    return captured

def session_state(session):
    with session.lock:
        board = session.board
        legal = [m.uci() for m in board.legal_moves]
        pieces = {chess.square_name(sq): PIECES[(p.color, p.piece_type)] for sq, p in board.piece_map().items()}
        san, temp = [], chess.Board()
        for move in board.move_stack:
            san.append(temp.san(move)); temp.push(move)
        check = chess.square_name(board.king(board.turn)) if board.is_check() else None
        last = chess.square_name(board.peek().from_square) + chess.square_name(board.peek().to_square) if board.move_stack else None
        over = session.resigned_by is not None or board.is_game_over(claim_draw=True)
        result = (("0-1" if session.resigned_by == chess.WHITE else "1-0")
                  if session.resigned_by is not None else
                  (board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None))
        if session.resigned_by is not None:
            status = "White resigned · TejasChess wins" if session.resigned_by == chess.WHITE else "Black resigned · TejasChess wins"
        else:
            status = status_text(board)
        captured = captured_material(board)
        return {
            "fen": board.fen(), "pieces": pieces, "legal": legal,
            "captured": captured,
            "turn": "white" if board.turn else "black", "check": check,
            "last": last, "san": san, "game_over": over, "result": result,
            "resigned": session.resigned_by is not None, "status": status,
            "human_color": "white" if session.human_color else "black",
            "is_human_turn": board.turn == session.human_color,
            "personal_book_positions": len(USER_MOVE_BOOK),
            "personality_loaded": engine.style_model is not None,
            "personality_error": engine.model_load_error,
        }

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "static"), **kwargs)

    def log_message(self, fmt, *args):
        print("[http]", fmt % args)

    def _headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")

    def _json(self, obj, code=200, session_id=None):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._headers()
        if session_id:
            secure = os.environ.get("RENDER") == "true" or self.headers.get("X-Forwarded-Proto", "").lower() == "https"
            cookie = f"tejasboard_sid={session_id}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_TTL_SECONDS}"
            if secure:
                cookie += "; Secure"
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(raw)

    def _session(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            sid = cookie["tejasboard_sid"].value if "tejasboard_sid" in cookie else None
        except Exception:
            sid = None
        return get_session(sid)

    def _read_json(self):
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("Invalid Content-Length")
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            return self._json({"ok": True, "engine_loaded": engine is not None})
        if path == "/api/state":
            sid, session = self._session()
            return self._json(session_state(session), session_id=sid)
        if path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if not path.startswith("/api/"):
            return self._json({"error": "Not found"}, 404)
        sid, session = self._session()
        try:
            data = self._read_json()
            if path == "/api/move":
                with session.lock:
                    board = session.board
                    if session.resigned_by is not None or board.is_game_over(claim_draw=True):
                        return self._json({"error": "Game is over."}, 409, sid)
                    if board.turn != session.human_color:
                        return self._json({"error": "It is TejasChess’ turn."}, 409, sid)
                    uci = data.get("uci", "")
                    if not isinstance(uci, str) or len(uci) not in (4, 5):
                        return self._json({"error": "Invalid move format"}, 400, sid)
                    try: move = chess.Move.from_uci(uci)
                    except ValueError: return self._json({"error": "Invalid move format"}, 400, sid)
                    if move not in board.legal_moves:
                        return self._json({"error": "Illegal move"}, 400, sid)
                    san = board.san(move); board.push(move)
                return self._json({"ok": True, "san": san, "state": session_state(session)}, session_id=sid)

            if path == "/api/undo":
                with session.lock:
                    session.resigned_by = None
                    if session.board.move_stack: session.board.pop()
                    if session.board.move_stack: session.board.pop()
                return self._json({"ok": True, "state": session_state(session)}, session_id=sid)

            if path == "/api/reset":
                color = data.get("human_color", "white")
                if color not in ("white", "black"):
                    return self._json({"error": "Invalid side"}, 400, sid)
                with session.lock:
                    session.resigned_by = None
                    session.human_color = chess.WHITE if color == "white" else chess.BLACK
                    session.board.reset()
                return self._json({"ok": True, "state": session_state(session)}, session_id=sid)

            if path == "/api/resign":
                with session.lock:
                    board = session.board
                    if session.resigned_by is not None or board.is_game_over(claim_draw=True):
                        return self._json({"error": "Game is already over."}, 409, sid)
                    if board.turn != session.human_color:
                        return self._json({"error": "Wait for TejasChess to finish its move."}, 409, sid)
                    session.resigned_by = session.human_color
                return self._json({"ok": True, "state": session_state(session)}, session_id=sid)

            if path == "/api/engine":
                # Serialize access to the shared search object; other visitors retain
                # independent boards and can continue making moves while queued.
                with engine_lock:
                    with session.lock:
                        snapshot = session.board.copy(stack=True)
                        if session.resigned_by is not None or snapshot.is_game_over(claim_draw=True):
                            return self._json({"error": "Game is over"}, 400, sid)
                        if snapshot.turn == session.human_color:
                            return self._json({"error": "It is the human player’s turn."}, 400, sid)
                    fen_key = " ".join(snapshot.fen().split()[:4])
                    memory = USER_MOVE_BOOK.get(fen_key)
                    memory_move = None
                    if memory:
                        for option in memory.get("moves", []):
                            try: candidate = chess.Move.from_uci(option["uci"])
                            except (ValueError, KeyError, TypeError): continue
                            if candidate in snapshot.legal_moves:
                                memory_move = candidate
                                break
                    result = engine.choose_move(snapshot, depth=ENGINE_DEPTH, time_limit=10.0)
                    move = memory_move or result.get("move")
                    with session.lock:
                        if session.board.fen() != snapshot.fen():
                            return self._json({"error": "Position changed while engine was thinking"}, 409, sid)
                        if move is None or move not in session.board.legal_moves:
                            return self._json({"error": "Engine did not return a legal move"}, 500, sid)
                        san = session.board.san(move); session.board.push(move)
                return self._json({"ok": True, "san": san, "engine": {
                    "personality_applied": result.get("personality_applied", False),
                    "baseline_move": result.get("baseline_move").uci() if result.get("baseline_move") else None,
                    "move": move.uci(), "depth": result.get("depth"), "score_cp": result.get("score_cp"),
                    "personality_weight": PERSONALITY_WEIGHT, "loss_budget_cp": LOSS_BUDGET_CP,
                    "candidate_count": result.get("candidate_count"),
                    "personality_engine_loss_cp": result.get("personality_engine_loss_cp"),
                    "used_personal_game_memory": memory_move is not None,
                    "personal_memory_games": memory.get("games_seen", 0) if memory_move is not None else 0,
                }, "state": session_state(session)}, session_id=sid)

            return self._json({"error": "Not found"}, 404, sid)
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json({"error": str(exc)}, 400, sid)
        except Exception as exc:
            print(f"[error] {type(exc).__name__}: {exc}")
            return self._json({"error": "Internal server error"}, 500, sid)

def main():
    global ENGINE_DEPTH
    parser = argparse.ArgumentParser(description="TejasBoard web chess app")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--depth", type=int, default=ENGINE_DEPTH)
    args = parser.parse_args()
    ENGINE_DEPTH = max(1, min(8, args.depth))
    port = args.port or int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    print(f"TejasBoard listening on 0.0.0.0:{port}")
    print(f"Personality weight: {PERSONALITY_WEIGHT}; loss window: {LOSS_BUDGET_CP} cp")
    print(f"Personal game-memory positions: {len(USER_MOVE_BOOK):,}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping TejasBoard...")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
