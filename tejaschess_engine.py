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
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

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


STYLE_BASE_FEATURES = [
    "is_capture", "gives_check", "is_castling", "center_destination",
    "captured_value", "captures_queen", "opponent_checking_replies",
    "opponent_capturing_replies", "destination_undefended_attacked",
    "destination_attacked_after", "destination_defended_after",
    "both_queens_after", "opponent_legal_moves_after"
]
STYLE_MODEL_FEATURES = ["delta_" + x for x in STYLE_BASE_FEATURES]
STYLE_PIECE_VALUES = {chess.PAWN:1, chess.KNIGHT:3, chess.BISHOP:3,
                      chess.ROOK:5, chess.QUEEN:9}
STYLE_CENTER = {chess.D4,chess.E4,chess.D5,chess.E5,
                chess.C4,chess.F4,chess.C5,chess.F5}

def _style_features(board, move):
    mover=board.turn
    captured=board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured=chess.Piece(chess.PAWN,not mover)
    gives_check=board.gives_check(move)
    is_capture=board.is_capture(move)
    is_castling=board.is_castling(move)
    child=board.copy()
    child.push(move)
    replies=list(child.legal_moves)
    opponent_caps=sum(child.is_capture(r) for r in replies)
    opponent_checks=0
    for reply in replies:
        child.push(reply)
        try: opponent_checks += int(child.is_check())
        finally: child.pop()
    attacked=child.is_attacked_by(not mover,move.to_square)
    defended=child.is_attacked_by(mover,move.to_square)
    return {
        "is_capture":float(is_capture),
        "gives_check":float(gives_check),
        "is_castling":float(is_castling),
        "center_destination":float(move.to_square in STYLE_CENTER),
        "captured_value":float(STYLE_PIECE_VALUES.get(captured.piece_type,0) if captured else 0),
        "captures_queen":float(bool(captured and captured.piece_type==chess.QUEEN)),
        "opponent_checking_replies":float(opponent_checks),
        "opponent_capturing_replies":float(opponent_caps),
        "destination_undefended_attacked":float(bool(attacked and not defended)),
        "destination_attacked_after":float(attacked),
        "destination_defended_after":float(defended),
        "both_queens_after":float(bool(child.pieces(chess.QUEEN,chess.WHITE) and child.pieces(chess.QUEEN,chess.BLACK))),
        "opponent_legal_moves_after":float(len(replies))
    }

class TejasChessPersonalized(TejasChess):
    def __init__(self, model_path=None, personality_weight=20.0,
                 loss_budget_cp=15.0, candidate_depth=3,
                 top_k=12, max_candidates=32, tt_size=300_000):
        super().__init__(tt_size=tt_size)
        self.personality_weight=float(personality_weight)
        self.loss_budget_cp=float(loss_budget_cp)
        self.candidate_depth=int(candidate_depth)
        self.top_k=int(top_k)
        self.max_candidates=int(max_candidates)
        self.style_model=None
        self.model_load_error=None
        if model_path is None:
            model_path=Path(__file__).with_name("tejaschess_style_model.joblib")
        try:
            self.style_model=joblib.load(str(model_path))
            fitted=list(getattr(self.style_model,"feature_names_in_",[]))
            if fitted and fitted!=STYLE_MODEL_FEATURES:
                raise ValueError("Style-model feature order does not match engine feature schema.")
        except Exception as exc:
            self.model_load_error=repr(exc)
            self.personality_weight=0.0

    def _candidate_pool(self,board,baseline_move):
        ranked=[]
        evaluator=TejasChess()
        for move in list(board.legal_moves):
            child=board.copy(); child.push(move)
            ranked.append((-float(evaluator.evaluate(child)),move))
        ranked.sort(key=lambda x:x[0],reverse=True)
        static_top=[m for _,m in ranked[:self.top_k]]
        forcing=[m for m in board.legal_moves
                 if board.is_capture(m) or m.promotion or board.gives_check(m)]
        ordered=list(dict.fromkeys(static_top+forcing+([baseline_move] if baseline_move else [])))
        selected=ordered[:self.max_candidates]
        if baseline_move is not None and baseline_move not in selected:
            selected[-1]=baseline_move
        return selected

    def _fixed_candidate_score(self,board,move):
        child=board.copy(); child.push(move)
        evaluator=TejasChess()
        evaluator.start_time=time.monotonic()
        evaluator.time_limit=None
        evaluator.nodes=evaluator.qnodes=0
        evaluator.pv_table=[[] for _ in range(MAX_PLY)]
        return float(-evaluator.negamax(
            child,max(0,self.candidate_depth-1),-INF,INF,1
        ))

    def choose_move(self,board,depth=4,time_limit=None):
        # Weight zero is an exact pass-through to the validated baseline.
        if self.personality_weight<=0 or self.style_model is None:
            return super().choose_move(board,depth=depth,time_limit=time_limit)

        baseline=super().choose_move(board,depth=depth,time_limit=time_limit)
        baseline_move=baseline["move"]
        if baseline_move is None or baseline_move not in list(board.legal_moves):
            return baseline

        candidates=self._candidate_pool(board,baseline_move)
        scored=[]
        for move in candidates:
            scored.append({
                "move":move,
                "engine_cp":self._fixed_candidate_score(board,move),
                "features":_style_features(board,move)
            })
        base=next((x for x in scored if x["move"]==baseline_move),None)
        if base is None: return baseline

        best_cp=max(x["engine_cp"] for x in scored)
        # Personality is the decision-maker, not a tiny bonus on top of baseline.
        # Keep a tactical safety envelope, then let learned preferences rank viable moves.
        eligible=[x for x in scored if x["engine_cp"]>=best_cp-self.loss_budget_cp]
        rows=[]
        for item in eligible:
            rows.append({
                "delta_"+name:item["features"][name]-base["features"][name]
                for name in STYLE_BASE_FEATURES
            })
        X=pd.DataFrame(rows,columns=STYLE_MODEL_FEATURES)
        zero=pd.DataFrame([np.zeros(len(STYLE_MODEL_FEATURES))],columns=STYLE_MODEL_FEATURES)
        baseline_utility=float(self.style_model.decision_function(zero)[0])
        utilities=self.style_model.decision_function(X)-baseline_utility
        for item,utility in zip(eligible,utilities):
            item["style_utility"]=float(utility)
            # 50 is now meaningful; engine score is a safety/tie-break signal.
            item["combined_score"]=self.personality_weight*float(utility) + 0.12*(item["engine_cp"]-best_cp)

        selected=max(eligible,key=lambda x:(x["combined_score"],x["engine_cp"]))
        result=dict(baseline)
        result.update({
            "move":selected["move"],
            "personality_applied":selected["move"]!=baseline_move,
            "baseline_move":baseline_move,
            "personality_weight":self.personality_weight,
            "loss_budget_cp":self.loss_budget_cp,
            "candidate_count":len(candidates),
            "eligible_candidate_count":len(eligible),
            "candidate_score_cp":selected["engine_cp"],
            "candidate_best_score_cp":best_cp,
            "personality_engine_loss_cp":best_cp-selected["engine_cp"],
            "style_utility":selected["style_utility"],
            "personality_decision":"style-first-within-safety-window"
        })
        return result


def uci_loop():
    engine=TejasChessPersonalized()
    board=chess.Board()
    print("id name TejasChess 1.0",flush=True)
    print("id author TejasChess Project",flush=True)
    print("option name PersonalityWeight type spin default 20 min 0 max 50",flush=True)
    print("option name LossBudgetCP type spin default 15 min 0 max 100",flush=True)
    print("option name CandidateDepth type spin default 3 min 2 max 5",flush=True)
    print("option name TopK type spin default 12 min 4 max 30",flush=True)
    print("option name MaxCandidates type spin default 32 min 8 max 48",flush=True)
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
            print("option name PersonalityWeight type spin default 20 min 0 max 50",flush=True)
            print("option name LossBudgetCP type spin default 15 min 0 max 100",flush=True)
            print("option name CandidateDepth type spin default 3 min 2 max 5",flush=True)
            print("option name TopK type spin default 12 min 4 max 30",flush=True)
            print("option name MaxCandidates type spin default 32 min 8 max 48",flush=True)
            print("uciok",flush=True)
        elif cmd=="isready": print("readyok",flush=True)
        elif cmd=="ucinewgame": board=chess.Board(); engine.tt.clear()
        elif cmd=="setoption":
            try:
                ni=parts.index("name")+1
                vi=parts.index("value")
                option_name=" ".join(parts[ni:vi]).lower()
                option_value=" ".join(parts[vi+1:])
                if option_name=="personalityweight":
                    engine.personality_weight=float(option_value)
                elif option_name=="lossbudgetcp":
                    engine.loss_budget_cp=float(option_value)
                elif option_name=="candidatedepth":
                    engine.candidate_depth=max(2,min(5,int(option_value)))
                elif option_name=="topk":
                    engine.top_k=max(4,min(30,int(option_value)))
                elif option_name=="maxcandidates":
                    engine.max_candidates=max(8,min(48,int(option_value)))
                print(f"info string set {option_name} = {option_value}",flush=True)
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
            if result.get("personality_applied",False):
                score=int(result.get("candidate_score_cp",score))
                pv=[move]
            elapsed=int((time.monotonic()-t)*1000)
            print(f"info depth {result['depth']} score cp {score} nodes {result['nodes']} time {elapsed} pv {' '.join(m.uci() for m in pv)}")
            if "personality_applied" in result:
                print(f"info string personality applied={result['personality_applied']} candidates={result['candidate_count']} eligible={result['eligible_candidate_count']} loss_cp={result['personality_engine_loss_cp']:.1f}")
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
    e=TejasChessPersonalized(); r=e.choose_move(board,args.depth)
    print("Position:",board.fen())
    print("Move:",board.san(r["move"]) if r["move"] else "none")
    print("UCI:",r["move"].uci() if r["move"] else "none")
    print("Score (side to move, cp):",r["score_cp"])
    print("Completed depth:",r["depth"],"Nodes:",r["nodes"],"QNodes:",r["qnodes"])
    print("PV:", " ".join(m.uci() for m in r["pv"]))

if __name__=="__main__": main()
