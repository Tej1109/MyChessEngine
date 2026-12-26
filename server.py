from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse
import json, threading, argparse
import chess
from tejaschess_engine import TejasChessPersonalized

ROOT = Path(__file__).resolve().parent
board = chess.Board()
human_color = chess.WHITE
lock = threading.RLock()
engine_lock = threading.Lock()
move_stack = []
resigned_by = None
ENGINE_DEPTH = 4
PERSONALITY_WEIGHT = 50.0
LOSS_BUDGET_CP = 300.0
BOOK_PATH = ROOT / 'tejas_personal_move_book.json'
try:
    USER_MOVE_BOOK = json.loads(BOOK_PATH.read_text(encoding='utf-8'))
except Exception:
    USER_MOVE_BOOK = {}
engine = TejasChessPersonalized(
    model_path=ROOT / 'tejaschess_style_model.joblib',
    personality_weight=PERSONALITY_WEIGHT,
    loss_budget_cp=LOSS_BUDGET_CP,
    candidate_depth=3,
    top_k=20,
    max_candidates=40,
)

PIECES = {
    (chess.WHITE, chess.KING): '♔', (chess.WHITE, chess.QUEEN): '♕',
    (chess.WHITE, chess.ROOK): '♖', (chess.WHITE, chess.BISHOP): '♗',
    (chess.WHITE, chess.KNIGHT): '♘', (chess.WHITE, chess.PAWN): '♙',
    (chess.BLACK, chess.KING): '♚', (chess.BLACK, chess.QUEEN): '♛',
    (chess.BLACK, chess.ROOK): '♜', (chess.BLACK, chess.BISHOP): '♝',
    (chess.BLACK, chess.KNIGHT): '♞', (chess.BLACK, chess.PAWN): '♟',
}

def state():
    with lock:
        legal = [m.uci() for m in board.legal_moves]
        pieces = {chess.square_name(sq): PIECES[(p.color, p.piece_type)] for sq, p in board.piece_map().items()}
        san = []
        temp = chess.Board()
        for m in board.move_stack:
            san.append(temp.san(m)); temp.push(m)
        check = chess.square_name(board.king(board.turn)) if board.is_check() else None
        last = chess.square_name(board.peek().from_square) + chess.square_name(board.peek().to_square) if board.move_stack else None
        return {
            'fen': board.fen(), 'pieces': pieces, 'legal': legal, 'turn': 'white' if board.turn else 'black',
            'check': check, 'last': last, 'san': san, 'game_over': bool(resigned_by) or board.is_game_over(claim_draw=True),
            'result': ('0-1' if resigned_by == chess.WHITE else '1-0') if resigned_by is not None else (board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None),
            'resigned': resigned_by is not None,
            'status': ('White resigned · TejasChess wins' if resigned_by == chess.WHITE else 'Black resigned · TejasChess wins') if resigned_by is not None else status_text(), 'human_color': 'white' if human_color else 'black',
            'is_human_turn': board.turn == human_color, 'personal_book_positions': len(USER_MOVE_BOOK),
            'personality_loaded': engine.style_model is not None,
            'personality_error': engine.model_load_error,
        }

def status_text():
    if board.is_checkmate(): return ('Black' if board.turn else 'White') + ' wins · checkmate'
    if board.is_stalemate(): return 'Draw · stalemate'
    if board.is_insufficient_material(): return 'Draw · insufficient material'
    if board.is_seventyfive_moves(): return 'Draw · 75-move rule'
    if board.is_fivefold_repetition(): return 'Draw · fivefold repetition'
    side = 'White' if board.turn else 'Black'
    return side + (' to move · check' if board.is_check() else ' to move')

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs): super().__init__(*args, directory=str(ROOT / 'static'), **kwargs)
    def log_message(self, fmt, *args): print('[http]', fmt % args)
    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/state': return self._json(state())
        if path == '/': self.path = '/index.html'
        return super().do_GET()
    def do_POST(self):
        global board, human_color, resigned_by
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get('Content-Length','0')); data = json.loads(self.rfile.read(length) or b'{}')
            if path == '/api/move':
                with lock:
                    if resigned_by is not None or board.is_game_over(claim_draw=True): return self._json({'error':'Game is over.'},409)
                    if board.turn != human_color: return self._json({'error':'It is TejasChess’ turn.'}, 409)
                    move = chess.Move.from_uci(data.get('uci',''))
                    if move not in board.legal_moves: return self._json({'error':'Illegal move'},400)
                    san = board.san(move); board.push(move)
                return self._json({'ok':True,'san':san,'state':state()})
            if path == '/api/undo':
                with lock:
                    resigned_by = None
                    if board.move_stack: board.pop()
                    if board.move_stack: board.pop()
                return self._json({'ok':True,'state':state()})
            if path == '/api/reset':
                with lock:
                    resigned_by = None
                    human_color = chess.WHITE if data.get('human_color', 'white') == 'white' else chess.BLACK
                    board.reset()
                return self._json({'ok':True,'state':state()})
            if path == '/api/resign':
                with lock:
                    if resigned_by is not None or board.is_game_over(claim_draw=True): return self._json({'error':'Game is already over.'},409)
                    if board.turn != human_color: return self._json({'error':'Wait for TejasChess to finish its move.'},409)
                    resigned_by = human_color
                return self._json({'ok':True,'state':state()})
            if path == '/api/engine':
                with engine_lock:
                    with lock:
                        snapshot = board.copy(stack=True)
                        if resigned_by is not None or snapshot.is_game_over(claim_draw=True): return self._json({'error':'Game is over'},400)
                        if snapshot.turn == human_color: return self._json({'error':'It is the human player’s turn.'},400)
                        if snapshot.is_game_over(claim_draw=True): return self._json({'error':'Game is over'},400)
                    # Exact-position memory: when this position occurred in Tejas' own games,
                    # prefer his most frequently played legal move. Otherwise use the personalized engine.
                    fen_key = ' '.join(snapshot.fen().split()[:4])
                    memory = USER_MOVE_BOOK.get(fen_key)
                    memory_move = None
                    if memory:
                        for option in memory.get('moves', []):
                            candidate = chess.Move.from_uci(option['uci'])
                            if candidate in snapshot.legal_moves:
                                memory_move = candidate
                                break
                    result = engine.choose_move(snapshot, depth=ENGINE_DEPTH, time_limit=10.0)
                    move = memory_move or result.get('move')
                    with lock:
                        if board.fen() != snapshot.fen(): return self._json({'error':'Position changed while engine was thinking'},409)
                        if move is None or move not in board.legal_moves: return self._json({'error':'Engine did not return a legal move'},500)
                        san = board.san(move); board.push(move)
                    return self._json({'ok':True,'san':san,'engine':{
                        'personality_applied':result.get('personality_applied',False),
                        'baseline_move':result.get('baseline_move').uci() if result.get('baseline_move') else None,
                        'move':move.uci(),'depth':result.get('depth'),'score_cp':result.get('score_cp'),
                        'personality_weight':PERSONALITY_WEIGHT,'loss_budget_cp':LOSS_BUDGET_CP,
                        'candidate_count':result.get('candidate_count'),
                        'personality_engine_loss_cp':result.get('personality_engine_loss_cp'),
                        'used_personal_game_memory':memory_move is not None,
                        'personal_memory_games':memory.get('games_seen', 0) if memory_move is not None else 0
                    },'state':state()})
            return self._json({'error':'Not found'},404)
        except Exception as exc: return self._json({'error':str(exc)},500)

def main():
    global ENGINE_DEPTH
    parser=argparse.ArgumentParser(description='TejasBoard standalone local chess app')
    parser.add_argument('--port',type=int,default=8765); parser.add_argument('--depth',type=int,default=4)
    args=parser.parse_args(); ENGINE_DEPTH=max(1,min(8,args.depth))
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'TejasBoard is running at http://127.0.0.1:{args.port}')
    print(f'Personality: max configured weight {PERSONALITY_WEIGHT}, candidate loss window {LOSS_BUDGET_CP} cp')
    print(f'Personal game-memory positions: {len(USER_MOVE_BOOK):,}')
    print('Press Ctrl+C to stop.')
    try: server.serve_forever()
    except KeyboardInterrupt: print('\nStopping TejasBoard...')
    finally: server.server_close()
if __name__=='__main__': main()
