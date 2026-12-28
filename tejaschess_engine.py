"""
TejasChess 0.2 — validated search-core revision.
python-chess provides board representation and legal move generation.
Evaluation and search are implemented here.
"""
from __future__ import annotations
import argparse, sys, time
from dataclasses import dataclass
from typing import Optional
import chess
import chess.polyglot

MATE = 100_000
INF = 200_000
MAX_PLY = 96
MATE_THRESHOLD = MATE - MAX_PLY
VALUES = {chess.PAWN:100, chess.KNIGHT:320, chess.BISHOP:335,
          chess.ROOK:500, chess.QUEEN:900, chess.KING:0}

@dataclass
class TTEntry:
    depth: int
    score: int
    flag: int                 # 0 exact, 1 lower, 2 upper
    move: Optional[chess.Move]

class SearchTimeout(Exception):
    pass

class TejasChess:
    def __init__(self, tt_size=300_000):
        self.tt = {}
        self.tt_size = tt_size
        self.nodes = self.qnodes = 0
        self.start_time = 0.0
        self.time_limit = None
        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = {}
        self.pv_table = [[] for _ in range(MAX_PLY)]
        self.completed_depth = 0

    @staticmethod
    def _relative_square(square, color):
        return square if color == chess.WHITE else chess.square_mirror(square)

    def evaluate_white(self, board):
        """White-relative tapered evaluation, returned in side-to-move view by evaluate()."""
        mg, eg = 0, 0
        phase = 0
        pawns = {c: list(board.pieces(chess.PAWN, c)) for c in (chess.WHITE, chess.BLACK)}
        for sq, p in board.piece_map().items():
            sign = 1 if p.color == chess.WHITE else -1
            rsq = self._relative_square(sq, p.color)
            f, r = chess.square_file(rsq), chess.square_rank(rsq)
            center = 7 - (abs(3.5-f) + abs(3.5-r))
            val = VALUES[p.piece_type]
            mg_bonus = eg_bonus = 0
            if p.piece_type == chess.PAWN:
                mg_bonus = r*5 + int((3.5-abs(3.5-f))*2)
                eg_bonus = r*10 + int((3.5-abs(3.5-f))*3)
                # Passed-pawn bonus: no enemy pawn ahead on same/adjacent files.
                enemy = pawns[not p.color]
                enemy_relative = [self._relative_square(e, p.color) for e in enemy]
                passed = not any(
                    abs(chess.square_file(e)-f) <= 1 and chess.square_rank(e) > r
                    for e in enemy_relative
                )
                if passed:
                    mg_bonus += 8 + r*3
                    eg_bonus += 12 + r*8
            elif p.piece_type == chess.KNIGHT:
                mg_bonus = int(center*5) - (12 if r == 0 else 0)
                eg_bonus = int(center*4)
                phase += 1
            elif p.piece_type == chess.BISHOP:
                mg_bonus = int(center*3)
                eg_bonus = int(center*4)
                phase += 1
            elif p.piece_type == chess.ROOK:
                mg_bonus = r*2
                eg_bonus = r*3
                phase += 2
            elif p.piece_type == chess.QUEEN:
                mg_bonus = int(center*1.5)
                eg_bonus = int(center*2)
                phase += 4
            elif p.piece_type == chess.KING:
                # Prefer castled/sheltered king in middlegame, central king in endgame.
                mg_bonus = -int(center*4) + (12 if f in (1,2,6) and r == 0 else 0)
                eg_bonus = int(center*6)
            mg += sign*(val+mg_bonus)
            eg += sign*(val+eg_bonus)

        for color, sign in ((chess.WHITE,1),(chess.BLACK,-1)):
            own = pawns[color]
            if len(board.pieces(chess.BISHOP,color)) >= 2:
                mg += sign*28; eg += sign*38
            # Doubled and isolated pawn penalties.
            file_counts = [sum(chess.square_file(s)==f for s in own) for f in range(8)]
            for f, count in enumerate(file_counts):
                if count > 1:
                    mg -= sign*12*(count-1); eg -= sign*10*(count-1)
                if count and (f == 0 or file_counts[f-1] == 0) and (f == 7 or file_counts[f+1] == 0):
                    mg -= sign*10*count; eg -= sign*8*count
            # Rooks on open/semi-open files.
            for sq in board.pieces(chess.ROOK,color):
                f = chess.square_file(sq)
                if not any(chess.square_file(p)==f for p in pawns[color]):
                    mg += sign*(18 if not any(chess.square_file(p)==f for p in pawns[not color]) else 9)
        phase = min(20, phase)
        score = (mg*phase + eg*(20-phase)) // 20
        return score

    def evaluate(self, board):
        if board.is_checkmate():
            return -MATE
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
            return 0
        score = self.evaluate_white(board)
        return score if board.turn == chess.WHITE else -score

    @staticmethod
    def score_to_tt(score, ply):
        if score >= MATE_THRESHOLD: return score + ply
        if score <= -MATE_THRESHOLD: return score - ply
        return score

    @staticmethod
    def score_from_tt(score, ply):
        if score >= MATE_THRESHOLD: return score - ply
        if score <= -MATE_THRESHOLD: return score + ply
        return score

    def check_time(self):
        if self.time_limit is not None and time.monotonic()-self.start_time >= self.time_limit:
            raise SearchTimeout

    def move_order_score(self, board, move, tt_move, ply):
        if move == tt_move: return 2_000_000
        if move.promotion: return 1_000_000 + VALUES.get(move.promotion,0)
        if board.is_capture(move):
            victim = chess.PAWN if board.is_en_passant(move) else (board.piece_type_at(move.to_square) or chess.PAWN)
            attacker = board.piece_type_at(move.from_square) or chess.PAWN
            return 900_000 + VALUES[victim]*10 - VALUES[attacker]
        if ply < MAX_PLY:
            if move == self.killers[ply][0]: return 800_000
            if move == self.killers[ply][1]: return 790_000
        return self.history.get((board.turn,move.from_square,move.to_square),0)

    def ordered_moves(self, board, tt_move, ply):
        moves = list(board.legal_moves)
        moves.sort(key=lambda m:self.move_order_score(board,m,tt_move,ply),reverse=True)
        return moves

    def quiescence(self, board, alpha, beta, ply):
        self.qnodes += 1
        self.check_time()
        if board.is_checkmate(): return -MATE+ply
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock>=100 or board.is_repetition(3):
            return 0
        if ply >= MAX_PLY-1: return self.evaluate(board)
        in_check = board.is_check()
        if not in_check:
            stand = self.evaluate(board)
            if stand >= beta: return beta
            alpha = max(alpha,stand)
            moves = list(board.generate_legal_captures())
            moves.extend(m for m in board.legal_moves if m.promotion and not board.is_capture(m))
        else:
            moves = list(board.legal_moves)
        moves.sort(key=lambda m:self.move_order_score(board,m,None,ply),reverse=True)
        for move in moves:
            board.push(move)
            try:
                score = -self.quiescence(board,-beta,-alpha,ply+1)
            finally:
                board.pop()
            if score >= beta: return beta
            alpha = max(alpha,score)
        return alpha

    def negamax(self, board, depth, alpha, beta, ply=0):
        self.nodes += 1
        self.check_time()
        self.pv_table[ply] = []
        if board.is_checkmate(): return -MATE+ply
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock>=100 or board.is_repetition(3):
            return 0
        if ply >= MAX_PLY-1: return self.evaluate(board)
        if depth <= 0: return self.quiescence(board,alpha,beta,ply)

        key = chess.polyglot.zobrist_hash(board)
        alpha_original, beta_original = alpha, beta
        entry = self.tt.get(key)
        tt_move = entry.move if entry else None
        # Never trust a cached move unless it is legal in this exact position.
        legal_now = list(board.legal_moves)
        if tt_move is not None and tt_move not in legal_now:
            entry = None
            tt_move = None

        # At the root, search the actual legal moves instead of returning a TT
        # cutoff whose stored PV may be incomplete or stale.
        if entry and entry.depth >= depth and ply != 0:
            tt_score = self.score_from_tt(entry.score,ply)
            if entry.flag == 0:
                if entry.move is not None:
                    self.pv_table[ply] = [entry.move]
                return tt_score
            if entry.flag == 1: alpha = max(alpha,tt_score)
            elif entry.flag == 2: beta = min(beta,tt_score)
            if alpha >= beta:
                if entry.move is not None:
                    self.pv_table[ply] = [entry.move]
                return tt_score

        best_score, best_move = -INF, None
        for move in self.ordered_moves(board,tt_move,ply):
            board.push(move)
            try:
                score = -self.negamax(board,depth-1,-beta,-alpha,ply+1)
                child_pv = self.pv_table[ply+1]
            finally:
                board.pop()
            if score > best_score:
                best_score,best_move = score,move
                self.pv_table[ply] = [move] + child_pv
            if score > alpha: alpha = score
            if alpha >= beta:
                if not board.is_capture(move) and ply < MAX_PLY:
                    if self.killers[ply][0] != move:
                        self.killers[ply][1] = self.killers[ply][0]
                        self.killers[ply][0] = move
                    hk = (board.turn,move.from_square,move.to_square)
                    self.history[hk] = min(1_000_000,self.history.get(hk,0)+depth*depth)
                break

        flag = 2 if best_score <= alpha_original else (1 if best_score >= beta_original else 0)
        if len(self.tt) >= self.tt_size: self.tt.clear()
        self.tt[key] = TTEntry(depth,self.score_to_tt(best_score,ply),flag,best_move)
        return best_score

    def search(self, board, max_depth=4, time_limit=None):
        # Repetition and move-count draw rules depend on the path to this position,
        # while the Polyglot key only describes the current board. Do not carry TT
        # scores across root searches with potentially different histories.
        self.tt.clear()
        self.nodes=self.qnodes=0
        self.start_time=time.monotonic()
        self.time_limit=time_limit
        self.killers=[[None,None] for _ in range(MAX_PLY)]
        self.history.clear()
        self.pv_table=[[] for _ in range(MAX_PLY)]
        self.completed_depth=0
        legal=list(board.legal_moves)
        if not legal: return None,self.evaluate(board),[]
        best_move=legal[0]
        best_score=self.evaluate(board)
        best_pv=[best_move]
        for depth in range(1,max_depth+1):
            try:
                self.pv_table=[[] for _ in range(MAX_PLY)]
                score=self.negamax(board,depth,-INF,INF,0)
                pv=self.pv_table[0]
                if pv and pv[0] in legal:
                    best_move,best_score,best_pv=pv[0],score,pv
                    self.completed_depth=depth
                elif depth == 1:
                    # Keep the legal fallback if a PV is unexpectedly absent/invalid.
                    self.completed_depth=depth
            except SearchTimeout:
                break
        return best_move,best_score,best_pv

    def choose_move(self,board,depth=4,time_limit=None):
        move,score,pv=self.search(board,depth,time_limit)
        return {"move":move,"score_cp":score,"depth":self.completed_depth,
                "nodes":self.nodes,"qnodes":self.qnodes,"pv":pv}


def uci_loop():
    engine=TejasChess()
    board=chess.Board()
    print("id name TejasChess 1.0",flush=True)
    print("id author TejasChess Project",flush=True)
    print("uciok",flush=True)
    while True:
        line=sys.stdin.readline()
        if not line: break
        parts=line.strip().split()
        if not parts: continue
        cmd=parts[0]
        if cmd=="uci":
            print("id name TejasChess 1.0",flush=True)
            print("id author TejasChess Project",flush=True)
            print("uciok",flush=True)
        elif cmd=="isready": print("readyok",flush=True)
        elif cmd=="ucinewgame": board=chess.Board(); engine.tt.clear()
        elif cmd=="setoption":
            try:
                ni=parts.index("name")+1
                vi=parts.index("value")
                option_name=" ".join(parts[ni:vi]).lower()
                option_value=" ".join(parts[vi+1:])
                print(f"info string unsupported option: {option_name}",flush=True)
            except Exception as e:
                print(f"info string setoption error: {e}",flush=True)
        elif cmd=="position":
            try:
                if parts[1]=="startpos":
                    board=chess.Board(); idx=parts.index("moves") if "moves" in parts else len(parts)
                elif parts[1]=="fen":
                    idx=parts.index("moves") if "moves" in parts else len(parts)
                    board=chess.Board(" ".join(parts[2:idx]))
                else: continue
                if "moves" in parts:
                    for u in parts[idx+1:]: board.push_uci(u)
            except Exception as e: print(f"info string position error: {e}",flush=True)
        elif cmd=="go":
            depth=4; movetime=None
            if "depth" in parts:
                try: depth=max(1,min(10,int(parts[parts.index("depth")+1])))
                except Exception: pass
            if "movetime" in parts:
                try: movetime=max(.05,int(parts[parts.index("movetime")+1])/1000)
                except Exception: pass
            t=time.monotonic()
            result=engine.choose_move(board,depth,movetime)
            move=result["move"]; score=result["score_cp"]; pv=result["pv"]
            elapsed=int((time.monotonic()-t)*1000)
            print(f"info depth {result['depth']} score cp {score} nodes {result['nodes']} time {elapsed} pv {' '.join(m.uci() for m in pv)}")
            print(f"bestmove {move.uci() if move else '0000'}",flush=True)
        elif cmd=="quit": break
        elif cmd=="stop":
            # Synchronous UCI search cannot receive stop until go has returned.
            print("info string stop is only observed between searches",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--uci",action="store_true")
    ap.add_argument("--depth",type=int,default=4)
    ap.add_argument("--fen")
    args=ap.parse_args()
    if args.uci: uci_loop(); return
    board=chess.Board(args.fen) if args.fen else chess.Board()
    e=TejasChess(); r=e.choose_move(board,args.depth)
    print("Position:",board.fen())
    print("Move:",board.san(r["move"]) if r["move"] else "none")
    print("UCI:",r["move"].uci() if r["move"] else "none")
    print("Score (side to move, cp):",r["score_cp"])
    print("Completed depth:",r["depth"],"Nodes:",r["nodes"],"QNodes:",r["qnodes"])
    print("PV:", " ".join(m.uci() for m in r["pv"]))

if __name__=="__main__": main()



# =====================================================================
# TEJASCHESS DNA v1 — POSITIONAL EVALUATION LAYER
# =====================================================================

import math as _dna_math

TEJAS_DNA_VERSION = "1.0"
TEJAS_DNA_SCALE = 18.0
TEJAS_DNA_MAX_CP = 120.0

TEJAS_DNA_WEIGHTS = {
    "initiative": 0.28304944159607365,
    "king_pressure": -0.10191912297117757,
    "attacked_enemy_pieces": 0.25663238078580647,
    "mobility_edge": 0.012053479005021888,
    "center_control": 0.06821941215396975,
    "piece_activity": 0.09212851933896726,
    "advanced_pawns": -0.07327404199221953,
    "open_rook_files": 0.37944850658130286,
    "bishop_pair": 0.0538733510885094,
    "king_safety": -0.22043705164886324
}


def _dna_king_pressure(board, color):
    """Attacking pressure exerted on the opposing king zone."""
    enemy_king = board.king(not color)

    if enemy_king is None:
        return 0.0

    kf = chess.square_file(enemy_king)
    kr = chess.square_rank(enemy_king)

    zone = []

    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f = kf + df
            r = kr + dr

            if 0 <= f < 8 and 0 <= r < 8:
                zone.append(chess.square(f, r))

    pressure = 0.0

    for sq in zone:
        attackers = board.attackers(color, sq)

        for attacker_sq in attackers:
            piece = board.piece_at(attacker_sq)

            if piece is None:
                continue

            values = {
                chess.PAWN: 0.5,
                chess.KNIGHT: 1.0,
                chess.BISHOP: 1.0,
                chess.ROOK: 1.2,
                chess.QUEEN: 1.5,
                chess.KING: 0.25
            }

            pressure += values.get(piece.piece_type, 0.5)

    return pressure


def _dna_attacked_enemy_pieces(board, color):
    """Net count of enemy pieces attacked versus own pieces attacked."""
    enemy_attacked = 0
    own_attacked = 0

    for sq, piece in board.piece_map().items():

        if piece.piece_type == chess.KING:
            continue

        if piece.color != color:
            if board.is_attacked_by(color, sq):
                enemy_attacked += 1

        else:
            if board.is_attacked_by(not color, sq):
                own_attacked += 1

    return float(enemy_attacked - own_attacked)


def _dna_mobility(board, color):
    """Legal mobility for a given side, independent of board.turn."""
    probe = board.copy(stack=False)
    probe.turn = color

    try:
        return float(sum(1 for _ in probe.legal_moves))
    except Exception:
        return 0.0


def _dna_center_control(board, color):
    center = [
        chess.D4, chess.E4,
        chess.D5, chess.E5
    ]

    return float(
        sum(
            len(board.attackers(color, sq))
            for sq in center
        )
    )


def _dna_piece_activity(board, color):
    """Total attacks generated by non-pawn, non-king pieces."""
    activity = 0.0

    for sq, piece in board.piece_map().items():

        if piece.color != color:
            continue

        if piece.piece_type in (chess.PAWN, chess.KING):
            continue

        activity += len(board.attacks(sq))

    return float(activity)


def _dna_advanced_pawns(board, color):
    total = 0.0

    for sq in board.pieces(chess.PAWN, color):

        rank = chess.square_rank(sq)

        relative_rank = (
            rank if color == chess.WHITE
            else 7 - rank
        )

        total += relative_rank

    return float(total)


def _dna_open_rook_files(board, color):
    own_pawns = list(board.pieces(chess.PAWN, color))
    enemy_pawns = list(board.pieces(chess.PAWN, not color))

    own_files = {
        chess.square_file(sq)
        for sq in own_pawns
    }

    enemy_files = {
        chess.square_file(sq)
        for sq in enemy_pawns
    }

    score = 0.0

    for rook_sq in board.pieces(chess.ROOK, color):

        f = chess.square_file(rook_sq)

        if f not in own_files:
            if f not in enemy_files:
                score += 1.0
            else:
                score += 0.5

    return score


def _dna_bishop_pair(board, color):
    return float(
        len(board.pieces(chess.BISHOP, color)) >= 2
    )


def _dna_king_safety(board, color):
    """Pawn shelter and nearby enemy attacking pressure."""
    king_sq = board.king(color)

    if king_sq is None:
        return -10.0

    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)

    forward = 1 if color == chess.WHITE else -1

    shelter = 0.0

    for df in (-1, 0, 1):

        f = kf + df
        r = kr + forward

        if 0 <= f < 8 and 0 <= r < 8:

            sq = chess.square(f, r)
            piece = board.piece_at(sq)

            if (
                piece is not None
                and piece.color == color
                and piece.piece_type == chess.PAWN
            ):
                shelter += 1.0

    # Enemy attacks in the king's immediate neighbourhood.
    danger = 0.0

    for df in (-2, -1, 0, 1, 2):
        for dr in (-2, -1, 0, 1, 2):

            f = kf + df
            r = kr + dr

            if 0 <= f < 8 and 0 <= r < 8:

                sq = chess.square(f, r)

                if board.is_attacked_by(not color, sq):
                    danger += 0.15

    return float(shelter - danger)


def _dna_state_features(board, color):
    """Ten positional features used by the runtime DNA layer."""

    pressure_for = _dna_king_pressure(board, color)
    pressure_against = _dna_king_pressure(board, not color)

    return {
        # Original feature name was initiative.
        # Its extraction semantics were pressure differential.
        "initiative": pressure_for - pressure_against,

        "king_pressure": pressure_for,

        "attacked_enemy_pieces":
            _dna_attacked_enemy_pieces(board, color),

        "mobility_edge":
            _dna_mobility(board, color)
            - _dna_mobility(board, not color),

        "center_control":
            _dna_center_control(board, color)
            - _dna_center_control(board, not color),

        "piece_activity":
            _dna_piece_activity(board, color)
            - _dna_piece_activity(board, not color),

        "advanced_pawns":
            _dna_advanced_pawns(board, color),

        "open_rook_files":
            _dna_open_rook_files(board, color)
            - _dna_open_rook_files(board, not color),

        "bishop_pair":
            _dna_bishop_pair(board, color)
            - _dna_bishop_pair(board, not color),

        "king_safety":
            _dna_king_safety(board, color)
            - _dna_king_safety(board, not color)
    }


def _dna_score_for_side(board, color):
    features = _dna_state_features(board, color)

    score = sum(
        TEJAS_DNA_WEIGHTS[name] * features[name]
        for name in TEJAS_DNA_WEIGHTS
    )

    return score


def _dna_evaluation_bonus_white(board):
    """White-relative DNA score, bounded for tactical safety."""

    white_score = _dna_score_for_side(board, chess.WHITE)
    black_score = _dna_score_for_side(board, chess.BLACK)

    raw = white_score - black_score

    bonus = TEJAS_DNA_SCALE * raw

    return max(
        -TEJAS_DNA_MAX_CP,
        min(TEJAS_DNA_MAX_CP, bonus)
    )


# Preserve the exact original evaluation function.
_TEJAS_BASE_EVALUATE_WHITE = TejasChess.evaluate_white


def _tejas_dna_evaluate_white(self, board):
    base_score = _TEJAS_BASE_EVALUATE_WHITE(self, board)

    dna_bonus = _dna_evaluation_bonus_white(board)

    return int(round(base_score + dna_bonus))


# Install the DNA-weighted evaluator.
TejasChess.evaluate_white = _tejas_dna_evaluate_white


def tejas_dna_diagnostics(board):
    """Human-readable explanation of the DNA evaluation contribution."""

    white_features = _dna_state_features(board, chess.WHITE)
    black_features = _dna_state_features(board, chess.BLACK)

    white_score = _dna_score_for_side(board, chess.WHITE)
    black_score = _dna_score_for_side(board, chess.BLACK)

    return {
        "version": TEJAS_DNA_VERSION,
        "scale": TEJAS_DNA_SCALE,
        "white_features": white_features,
        "black_features": black_features,
        "white_dna_score": white_score,
        "black_dna_score": black_score,
        "dna_bonus_white_cp": _dna_evaluation_bonus_white(board)
    }


