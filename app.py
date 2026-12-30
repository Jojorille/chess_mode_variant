import asyncio, json, uuid, random, copy, time, os
from collections import deque
from pathlib import Path
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
from clash_chess import ClashChessEngine, TICK_INTERVAL
from bataille_formations import get_random_formation, apply_formation_to_board
from bataille_bot import get_bataille_bot
from dame_cachee_bot import OpponentHQBeliefTracker, choose_hidden_queen_pawn, get_dame_cachee_bot
from dame_cachee_bot_im import (
    AdvancedOpponentHQBeliefTracker,
    choose_im_hidden_queen_pawn,
    get_dame_cachee_im_bot,
)
from dame_cachee_bot_gm import (
    GMOpponentHQBeliefTracker,
    get_dame_cachee_gm_bot,
)
from clash_bot import get_clash_bot
from clash_bot_im import get_clash_im_bot

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class CrossOriginIsolationMiddleware:
    """Pure-ASGI middleware adding COOP/COEP headers for SharedArrayBuffer WASM."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"cross-origin-opener-policy", b"same-origin"))
                headers.append((b"cross-origin-embedder-policy", b"require-corp"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)

app.add_middleware(CrossOriginIsolationMiddleware)


@app.on_event("startup")
def preload_bot_models():
    """Load all server-side bot singletons once into RAM at startup (zero disk I/O per move)."""
    get_bataille_bot()
    get_dame_cachee_bot()
    get_dame_cachee_im_bot()
    get_dame_cachee_gm_bot()
    get_clash_bot()
    get_clash_im_bot()

PIECES_SCORE = {'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9, 'k': 3}
VALID_VARIANTS = ('classic', 'chess960', 'clubhouse', 'fog', 'antichess', 'hidden_queen', 'bataille', 'clash_chess')
SERVER_BOT_VARIANTS = ('bataille', 'hidden_queen', 'clash_chess')
CLIENT_BOT_VARIANTS = ('classic', 'chess960', 'clubhouse', 'fog')
BOT_VARIANTS = SERVER_BOT_VARIANTS + CLIENT_BOT_VARIANTS
VALID_BOT_LEVELS = ('beginner', 'amateur', 'im', 'gm')
FAIRY_ALLOWED_FILES = {
    'stockfish.js': 'application/javascript',
    'stockfish.wasm': 'application/wasm',
    'stockfish.worker.js': 'application/javascript',
}
FAIRY_ST_ALLOWED_FILES = {
    'stockfish.wasm.js': 'application/javascript',
    'stockfish.wasm': 'application/wasm',
}
BOT_AVATAR_FILES = {
    'profil_blanc_sf_pion.png',
    'profil_blanc_sf_fou.png',
    'profil_blanc_sf_roi.png',
    'profil_blanc_sf_dame.png',
    'profil_bot_noir_sf_pion.png',
    'profil_bot_noir_sf_fou.png',
    'profil_bot_noir_sf_roi.png',
    'profil_bot_noir_sf_dame.png',
}

BOT_MEDIA_MIME_TYPES = {
    '.png': 'image/png',
    '.webm': 'video/webm',
    '.webp': 'image/webp',
}

class ChessEngine:
    @staticmethod
    def get_piece_moves(board, r, c, turn, variant, hidden_queen, en_passant_target=None):
        piece = board[r][c]
        if not piece:
            return []
        
        # Verify piece belongs to active turn
        if turn == 'white' and not piece.isupper():
            return []
        if turn == 'black' and not piece.islower():
            return []

        piece_lower = piece.lower()
        moves = []
        
        is_hidden_queen = False
        if hidden_queen and hidden_queen.get(turn) == [r, c]:
            is_hidden_queen = True

        # Standard Pawn moves (when not acting as a hidden queen)
        if piece_lower == 'p' and not is_hidden_queen:
            dr = -1 if turn == 'white' else 1
            start_row = 6 if turn == 'white' else 1
            
            # Forward 1 square
            if 0 <= r + dr < 8 and board[r + dr][c] == '':
                moves.append({'from': [r, c], 'to': [r + dr, c], 'is_capture': False, 'is_ep': False, 'hq_reveal': False})
                # Forward 2 squares from start row (only if forward 1 is also empty)
                if r == start_row and 0 <= r + 2 * dr < 8 and board[r + 2 * dr][c] == '':
                    moves.append({'from': [r, c], 'to': [r + 2 * dr, c], 'is_capture': False, 'is_ep': False, 'hq_reveal': False})
            
            # Diagonal captures & En Passant
            for dc in [-1, 1]:
                if 0 <= r + dr < 8 and 0 <= c + dc < 8:
                    target = board[r + dr][c + dc]
                    is_enemy = (target and ((turn == 'white' and target.islower()) or (turn == 'black' and target.isupper())))
                    
                    if is_enemy:
                        moves.append({'from': [r, c], 'to': [r + dr, c + dc], 'is_capture': True, 'is_ep': False, 'hq_reveal': False})
                    elif en_passant_target == [r + dr, c + dc]:
                        moves.append({'from': [r, c], 'to': [r + dr, c + dc], 'is_capture': True, 'is_ep': True, 'hq_reveal': False})
                        
            return moves

        # Hidden Queen moves (moves like a Queen, but reveals ONLY if move is impossible for a pawn)
        if is_hidden_queen:
            dr_pawn = -1 if turn == 'white' else 1
            start_row = 6 if turn == 'white' else 1
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
            
            for dr, dc in directions:
                for step in range(1, 8):
                    nr, nc = r + dr * step, c + dc * step
                    if not (0 <= nr < 8 and 0 <= nc < 8):
                        break
                    target = board[nr][nc]
                    
                    # Blocked by friendly piece
                    if target != '' and ((turn == 'white' and target.isupper()) or (turn == 'black' and target.islower())):
                        break
                    
                    is_enemy = (target != '')
                    is_pawn_like = False
                    is_ep = False
                    
                    # Check if move mimics a natural legal pawn move
                    if dr == dr_pawn and dc == 0:
                        if step == 1 and not is_enemy:
                            is_pawn_like = True
                        elif step == 2 and r == start_row and not is_enemy and board[r + dr_pawn][c] == '':
                            is_pawn_like = True
                    elif dr == dr_pawn and abs(dc) == 1 and step == 1:
                        if is_enemy:
                            is_pawn_like = True
                        elif en_passant_target == [nr, nc]:
                            is_pawn_like = True
                            is_ep = True
                            is_enemy = True
                    
                    moves.append({
                        'from': [r, c],
                        'to': [nr, nc],
                        'is_capture': is_enemy,
                        'is_ep': is_ep,
                        'hq_reveal': not is_pawn_like
                    })
                    
                    if is_enemy:
                        break
            return moves

        # Standard pieces: Knight, Bishop, Rook, Queen, King
        directions = []
        max_steps = 1
        if piece_lower == 'n':
            directions = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
        elif piece_lower == 'b':
            directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            max_steps = 7
        elif piece_lower == 'r':
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            max_steps = 7
        elif piece_lower == 'q':
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
            max_steps = 7
        elif piece_lower == 'k':
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        for dr, dc in directions:
            for step in range(1, max_steps + 1):
                nr, nc = r + dr * step, c + dc * step
                if not (0 <= nr < 8 and 0 <= nc < 8):
                    break
                target = board[nr][nc]
                if target == '':
                    moves.append({'from': [r, c], 'to': [nr, nc], 'is_capture': False, 'is_ep': False})
                else:
                    if (turn == 'white' and target.islower()) or (turn == 'black' and target.isupper()):
                        moves.append({'from': [r, c], 'to': [nr, nc], 'is_capture': True, 'is_ep': False})
                    break
        return moves

    @staticmethod
    def is_square_attacked(board, target_r, target_c, attacker_color, hidden_queen=None):
        for r in range(8):
            for c in range(8):
                p = board[r][c]
                if p and ((attacker_color == 'white' and p.isupper()) or (attacker_color == 'black' and p.islower())):
                    opp_moves = ChessEngine.get_piece_moves(board, r, c, attacker_color, 'classic', hidden_queen)
                    for m in opp_moves:
                        if m['to'] == [target_r, target_c]:
                            return True
        return False

    @staticmethod
    def is_in_check(board, turn, hidden_queen=None):
        kr, kc = -1, -1
        king_char = 'K' if turn == 'white' else 'k'
        for r in range(8):
            for c in range(8):
                if board[r][c] == king_char:
                    kr, kc = r, c
                    break
            if kr != -1:
                break
        if kr == -1:
            return False

        opp = 'black' if turn == 'white' else 'white'
        return ChessEngine.is_square_attacked(board, kr, kc, opp, hidden_queen)

    @staticmethod
    def get_castling_moves(board, turn, variant, hidden_queen, castling_rights):
        if not castling_rights or variant not in ('classic', 'clubhouse', 'chess960', 'fog', 'hidden_queen'):
            return []
        rights = castling_rights.get(turn)
        if not rights:
            return []

        home_row = 7 if turn == 'white' else 0
        king_char = 'K' if turn == 'white' else 'k'
        rook_char = 'R' if turn == 'white' else 'r'
        opp = 'black' if turn == 'white' else 'white'

        king_col = None
        for c in range(8):
            if board[home_row][c] == king_char:
                king_col = c
                break
        if king_col is None:
            return []

        castling_moves = []
        side_targets = (
            ('kingside', 6, 5),
            ('queenside', 2, 3),
        )
        for side, king_dest, rook_dest in side_targets:
            rook_col = rights.get(side)
            if rook_col is None or not (0 <= rook_col < 8):
                continue
            if board[home_row][rook_col] != rook_char:
                continue

            # All squares traversed by King and Rook must be empty (except King & Rook themselves)
            path_min = min(king_col, king_dest, rook_col, rook_dest)
            path_max = max(king_col, king_dest, rook_col, rook_dest)
            blocked = False
            for c in range(path_min, path_max + 1):
                if c in (king_col, rook_col):
                    continue
                if board[home_row][c] != '':
                    blocked = True
                    break
            if blocked:
                continue

            # King cannot castle out of, through, or into check (except Fog of War where check is not enforced)
            if variant != 'fog':
                k_step = 1 if king_dest >= king_col else -1
                attacked = False
                for c in range(king_col, king_dest + k_step, k_step):
                    if ChessEngine.is_square_attacked(board, home_row, c, opp, hidden_queen):
                        attacked = True
                        break
                if attacked:
                    continue

            castling_moves.append({
                'from': [home_row, king_col],
                'to': [home_row, king_dest],
                'is_capture': False,
                'is_ep': False,
                'is_castling': side,
                'rook_from': [home_row, rook_col],
                'rook_to': [home_row, rook_dest],
            })

        return castling_moves

    @staticmethod
    def get_legal_moves(board, turn, variant, pockets, hidden_queen, en_passant_target=None, castling_rights=None):
        moves = []
        for r in range(8):
            for c in range(8):
                p = board[r][c]
                if p and ((turn == 'white' and p.isupper()) or (turn == 'black' and p.islower())):
                    moves.extend(ChessEngine.get_piece_moves(board, r, c, turn, variant, hidden_queen, en_passant_target))

        if castling_rights:
            moves.extend(ChessEngine.get_castling_moves(board, turn, variant, hidden_queen, castling_rights))
                    
        if variant == 'clubhouse':
            for r in range(8):
                for c in range(8):
                    if board[r][c] == '':
                        for p_type in set(pockets[turn]):
                            if p_type.lower() == 'p' and (r == 0 or r == 7):
                                continue
                            moves.append({'from': 'drop', 'to': [r, c], 'piece': p_type, 'is_capture': False, 'is_ep': False})
                            
        if variant == 'antichess':
            captures = [m for m in moves if m.get('is_capture')]
            if captures:
                moves = captures
            
        legal_moves = []
        for m in moves:
            if m.get('is_castling'):
                legal_moves.append(m)
                continue

            temp_board = copy.deepcopy(board)
            if m['from'] == 'drop':
                temp_board[m['to'][0]][m['to'][1]] = m['piece']
            else:
                sr, sc = m['from']
                tr, tc = m['to']
                temp_board[tr][tc] = temp_board[sr][sc]
                temp_board[sr][sc] = ''
                if m.get('is_ep'):
                    temp_board[sr][tc] = ''
                
            if variant not in ['fog', 'antichess']:
                temp_hq = copy.deepcopy(hidden_queen)
                if temp_hq and temp_hq.get(turn) == [sr, sc]:
                    temp_hq[turn] = [tr, tc]
                if not ChessEngine.is_in_check(temp_board, turn, temp_hq):
                    legal_moves.append(m)
            else:
                legal_moves.append(m)
                
        return legal_moves

    @staticmethod
    def calculate_vision(board, color, hidden_queen=None, en_passant_target=None):
        vision = [[False] * 8 for _ in range(8)]
        for r in range(8):
            for c in range(8):
                p = board[r][c]
                if p and ((color == 'white' and p.isupper()) or (color == 'black' and p.islower())):
                    # 1. Squares occupied by the player's own pieces are always visible
                    vision[r][c] = True
                    # 3. Pawns always see their forward capture diagonals
                    if p.lower() == 'p':
                        dr = -1 if color == 'white' else 1
                        for dc in (-1, 1):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8:
                                vision[nr][nc] = True

        # 2. Exact legal move destinations for this player
        legal_moves = ChessEngine.get_legal_moves(
            board, color, 'fog', {'white': [], 'black': []}, hidden_queen, en_passant_target
        )
        for m in legal_moves:
            tr, tc = m['to']
            vision[tr][tc] = True

        return vision

class GameRoom:
    def __init__(self, room_id, variant, host_color='white', clock_seconds=0, in_lobby=False, leader_color_choice='random', is_bot_game=False, bot_level='amateur'):
        self.room_id = room_id
        self.variant = variant if variant in VALID_VARIANTS else 'classic'
        self.host_color = host_color if host_color in ('white', 'black') else 'white'
        self.guest_color = 'black' if self.host_color == 'white' else 'white'
        self.clock_seconds = clock_seconds if (self.variant != 'clash_chess' and clock_seconds in (180, 300)) else None
        self.players = {}
        self.in_lobby = in_lobby
        self.is_bot_game = bool(is_bot_game and self.variant in BOT_VARIANTS)
        self.is_client_bot_game = bool(self.is_bot_game and self.variant in CLIENT_BOT_VARIANTS)
        self.bot_level = bot_level if bot_level in VALID_BOT_LEVELS else 'amateur'
        self.bot_color = self.guest_color if self.is_bot_game else None
        self.leader_ws = None
        self.leader_color_choice = leader_color_choice if leader_color_choice in ('white', 'black', 'random') else 'random'
        self.leader_launched = False
        self.guest_ready = False
        self.rematch_chooser = None
        self.clash_task = None
        self.clock_task = None
        self.countdown_task = None
        self.bot_task = None
        self.gm_hq_recent_cols = deque(maxlen=3)
        self.reset_state()

    def is_leader(self, ws):
        return ws is not None and ws is self.leader_ws

    def cancel_tasks(self):
        for task_attr in ('clash_task', 'clock_task', 'countdown_task', 'bot_task'):
            t = getattr(self, task_attr, None)
            if t and not t.done():
                t.cancel()
            setattr(self, task_attr, None)

    def assign_colors_for_choice(self, chooser_ws, choice):
        if self.is_bot_game:
            resolved = choice if choice in ('white', 'black') else random.choice(['white', 'black'])
            opp_color = 'black' if resolved == 'white' else 'white'
            ws = chooser_ws or next(iter(self.players.values()), None)
            if ws is not None:
                self.players = {resolved: ws}
            self.host_color = resolved
            self.guest_color = opp_color
            self.bot_color = opp_color
            return

        other_ws = next((s for s in self.players.values() if s is not chooser_ws), None)
        if chooser_ws is None and len(self.players) < 2:
            return
        resolved = choice if choice in ('white', 'black') else random.choice(['white', 'black'])
        opp_color = 'black' if resolved == 'white' else 'white'

        if chooser_ws is not None and other_ws is not None:
            self.players = {resolved: chooser_ws, opp_color: other_ws}
        elif chooser_ws is not None:
            self.players = {resolved: chooser_ws}
        elif 'white' in self.players and 'black' in self.players:
            ws_w, ws_b = self.players['white'], self.players['black']
            if random.choice([True, False]):
                self.players = {'white': ws_b, 'black': ws_w}

        if self.leader_ws is not None:
            leader_assigned = next((c for c, s in self.players.items() if s is self.leader_ws), None)
            if leader_assigned in ('white', 'black'):
                self.host_color = leader_assigned
                self.guest_color = 'black' if leader_assigned == 'white' else 'white'
        elif chooser_ws is not None:
            self.host_color = resolved
            self.guest_color = opp_color

    def enter_lobby(self):
        self.cancel_tasks()
        self.in_lobby = True
        self.leader_launched = False
        self.guest_ready = False
        self.rematch_requests.clear()
        self.rematch_chooser = None
        self.countdown_until = None
        self.countdown_seconds = 0
        self.countdown_started = False

    def start_match_from_lobby(self):
        self.cancel_tasks()
        self.assign_colors_for_choice(self.leader_ws, self.leader_color_choice)
        self.in_lobby = False
        self.leader_launched = False
        self.guest_ready = False
        self.rematch_chooser = None
        self.reset_state()
        self.update_legal_moves()

    def start_rematch_with_choice(self, chooser_ws, choice):
        self.cancel_tasks()
        self.assign_colors_for_choice(chooser_ws, choice)
        self.in_lobby = False
        self.leader_launched = False
        self.guest_ready = False
        self.rematch_chooser = None
        self.reset_state()
        self.update_legal_moves()

    def reset_state(self):
        self.turn = 'white'
        self.pockets = {'white': [], 'black': []}
        self.history = []
        self.last_move = None
        self.en_passant_target = None
        self.in_check = False
        self.win_reason = None
        self.rematch_chooser = None
        self.last_bot_think_ms = None

        self.hidden_queen = {'white': None, 'black': None}
        self.hidden_queen_revealed = {'white': False, 'black': False}
        self.hq_setup_locked = False
        self.hq_captured = {'white': False, 'black': False}
        self.hq_captured_notice = None
        self.bataille_ready = {'white': False, 'black': False} if self.variant == 'bataille' else None
        self.bataille_bench = {
            'white': ['R','N','B','Q','K','B','N','R','P','P','P','P','P','P','P','P'],
            'black': ['r','n','b','q','k','b','n','r','p','p','p','p','p','p','p','p'],
        }

        self.promotion_pending = None
        self.clash_engine = ClashChessEngine() if self.variant == 'clash_chess' else None
        self.next_clash_bot_action_at = 0.55

        self.board = self.init_board(self.variant)
        if self.is_bot_game and self.variant == 'bataille':
            self._deploy_bot_formation()
        self.bot_hq_tracker = (
            (
                GMOpponentHQBeliefTracker(self.bot_color)
                if self.bot_level == 'gm'
                else (
                    AdvancedOpponentHQBeliefTracker(self.bot_color)
                    if self.bot_level == 'im'
                    else OpponentHQBeliefTracker(self.bot_color)
                )
            )
            if (self.is_bot_game and self.variant == 'hidden_queen' and self.bot_color)
            else None
        )
        self.castling_rights = self._init_castling_rights()
        self.legal_moves = {}
        self.status = "waiting" if self.variant == 'clash_chess' else "playing"
        self.winner = None

        self.clocks = {'white': float(self.clock_seconds), 'black': float(self.clock_seconds)} if self.clock_seconds else None
        self.last_turn_timestamp = None
        self.countdown_until = None
        self.countdown_seconds = 0
        self.countdown_started = False
        self.rematch_requests = set()

        if self.setup_completed() and self.variant != 'clash_chess':
            self.record_history_snapshot()

    def _deploy_bot_formation(self):
        """Deploy one of the 10 strategic formations for the bot side."""
        if not self.bot_color or self.variant != 'bataille':
            return
        formation = get_random_formation(self.bot_color)
        apply_formation_to_board(self.board, self.bot_color, formation)
        self.bataille_bench[self.bot_color] = []
        self.bataille_ready[self.bot_color] = True

    def _init_castling_rights(self):
        if self.variant not in ('classic', 'clubhouse', 'chess960', 'fog', 'hidden_queen'):
            return None
        rights = {}
        for color, row, k_char, r_char in (('white', 7, 'K', 'R'), ('black', 0, 'k', 'r')):
            king_col = next((c for c in range(8) if self.board[row][c] == k_char), None)
            rook_cols = [c for c in range(8) if self.board[row][c] == r_char]
            if king_col is not None and len(rook_cols) >= 2:
                q_rook = min(rook_cols)
                k_rook = max(rook_cols)
                rights[color] = {
                    'queenside': q_rook if q_rook < king_col else None,
                    'kingside': k_rook if k_rook > king_col else None,
                }
            else:
                rights[color] = {'queenside': None, 'kingside': None}
        return rights

    def update_castling_rights_for_move(self, color, sr, sc, tr, tc, moving_piece):
        if not self.castling_rights:
            return
        home_row = 7 if color == 'white' else 0
        if moving_piece.lower() == 'k':
            self.castling_rights[color] = {'kingside': None, 'queenside': None}
        elif moving_piece.lower() == 'r' and sr == home_row:
            for side in ('kingside', 'queenside'):
                if self.castling_rights[color].get(side) == sc:
                    self.castling_rights[color][side] = None

        opp = 'black' if color == 'white' else 'white'
        opp_home = 7 if opp == 'white' else 0
        if tr == opp_home:
            for side in ('kingside', 'queenside'):
                if self.castling_rights[opp].get(side) == tc:
                    self.castling_rights[opp][side] = None

    def setup_completed(self):
        if self.variant == 'bataille':
            return bool(self.bataille_ready['white'] and self.bataille_ready['black'])
        if self.variant == 'hidden_queen':
            return bool(self.hq_setup_locked or (self.hidden_queen['white'] and self.hidden_queen['black']))
        return True

    def is_in_countdown(self):
        return self.countdown_until is not None and time.monotonic() < self.countdown_until

    def is_clock_active(self):
        return (
            self.clocks is not None
            and self.variant != 'clash_chess'
            and self.status in ('playing', 'awaiting_promotion')
            and self.setup_completed()
            and not self.is_in_countdown()
            and (self.is_bot_game or len(self.players) >= 2)
        )

    def sync_active_clock(self):
        if not self.is_clock_active():
            return False
        now = time.monotonic()
        if self.last_turn_timestamp is None:
            self.last_turn_timestamp = now
            return False
        elapsed = max(0.0, now - self.last_turn_timestamp)
        self.last_turn_timestamp = now
        self.clocks[self.turn] = max(0.0, self.clocks[self.turn] - elapsed)
        if self.clocks[self.turn] <= 0.0:
            self.clocks[self.turn] = 0.0
            self.status = 'game_over'
            self.winner = 'black' if self.turn == 'white' else 'white'
            self.win_reason = 'timeout'
            self.legal_moves = {}
            return True
        return False

    def record_history_snapshot(self):
        if self.variant == 'clash_chess':
            return
        entry = {
            'board': copy.deepcopy(self.board),
            'last_move': copy.deepcopy(self.last_move),
            'turn': self.turn,
            'vision_white': (
                ChessEngine.calculate_vision(self.board, 'white', self.hidden_queen, self.en_passant_target)
                if self.variant == 'fog'
                else None
            ),
            'vision_black': (
                ChessEngine.calculate_vision(self.board, 'black', self.hidden_queen, self.en_passant_target)
                if self.variant == 'fog'
                else None
            ),
        }
        self.history.append(entry)

    def reset_for_rematch(self):
        self.start_rematch_with_choice(None, 'random')

    def init_board(self, variant):
        empty_row = [''] * 8
        if variant in ('bataille', 'clash_chess'):
            return [empty_row.copy() for _ in range(8)]
            
        board = [
            ['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
            ['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
            empty_row.copy(), empty_row.copy(), empty_row.copy(), empty_row.copy(),
            ['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
            ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
        ]
        
        if variant == 'chess960':
            pieces = ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
            while True:
                random.shuffle(pieces)
                r1 = pieces.index('R')
                r2 = len(pieces) - 1 - pieces[::-1].index('R')
                k = pieces.index('K')
                b1 = pieces.index('B')
                b2 = len(pieces) - 1 - pieces[::-1].index('B')
                if r1 < k < r2 and (b1 % 2) != (b2 % 2):
                    break
            board[7] = pieces.copy()
            board[0] = [p.lower() for p in pieces]
            
        return board

    def get_masked_board(self, color):
        """Return (board_copy, vision_map) with server-side anti-cheat masking applied."""
        board_to_send = copy.deepcopy(self.board)
        vision_map = None

        # Hide opponent deployment in Bataille Chess until both players confirm ready
        if self.variant == 'bataille' and not (
            self.bataille_ready['white'] and self.bataille_ready['black']
        ):
            opp_ranks = range(0, 4) if color == 'white' else range(4, 8)
            for r in opp_ranks:
                for c in range(8):
                    board_to_send[r][c] = ''

        # Masking for Fog of War (only during active game; revealed at game_over for history/3 visions)
        if self.variant == 'fog':
            vision_map = ChessEngine.calculate_vision(
                self.board, color, self.hidden_queen, self.en_passant_target
            )
            if self.status != 'game_over':
                for r in range(8):
                    for c in range(8):
                        if not vision_map[r][c]:
                            board_to_send[r][c] = ''

        # Hide unrevealed hidden queens from the opponent
        if self.variant == 'hidden_queen':
            opp = 'black' if color == 'white' else 'white'
            if self.hidden_queen[opp] and not self.hidden_queen_revealed[opp]:
                r, c = self.hidden_queen[opp]
                if board_to_send[r][c].lower() == 'q':
                    board_to_send[r][c] = 'P' if opp == 'white' else 'p'

        return board_to_send, vision_map
        
    def update_legal_moves(self):
        if self.variant == 'clash_chess':
            self.legal_moves = {}
            return

        if self.status not in ["playing", "awaiting_promotion"]: 
            self.legal_moves = {}
            return
            
        if self.variant == 'hidden_queen':
            if not self.setup_completed():
                self.legal_moves = {}
                return
                
        if self.variant == 'bataille' and not (self.bataille_ready['white'] and self.bataille_ready['black']):
            self.legal_moves = {}
            return
            
        moves = ChessEngine.get_legal_moves(
            self.board,
            self.turn,
            self.variant,
            self.pockets,
            self.hidden_queen,
            self.en_passant_target,
            self.castling_rights,
        )
        self.in_check = (
            self.variant not in ('fog', 'antichess')
            and ChessEngine.is_in_check(self.board, self.turn, self.hidden_queen)
        )
        formatted = {}
        for m in moves:
            if m['from'] == 'drop':
                key = f"drop_{m['piece']}"
            else:
                key = f"{m['from'][0]},{m['from'][1]}"
            if key not in formatted:
                formatted[key] = []
            formatted[key].append(m)
        self.legal_moves = formatted
        
        if self.status == "playing":
            if self.variant == 'antichess':
                w_count = sum(1 for row in self.board for p in row if p and p.isupper())
                b_count = sum(1 for row in self.board for p in row if p and p.islower())
                
                if w_count == 0 or b_count == 0:
                    self.status = "game_over"
                    self.winner = 'white' if w_count == 0 else 'black'
                    self.legal_moves = {}
                elif not moves:
                    w_score = sum(PIECES_SCORE.get(p.lower(), 0) for row in self.board for p in row if p and p.isupper())
                    b_score = sum(PIECES_SCORE.get(p.lower(), 0) for row in self.board for p in row if p and p.islower())
                    self.status = "game_over"
                    self.winner = 'white' if b_score > w_score else ('black' if w_score > b_score else 'draw')
                    self.legal_moves = {}
            else:
                has_white_king = any(p == 'K' for row in self.board for p in row)
                has_black_king = any(p == 'k' for row in self.board for p in row)
                if not has_white_king:
                    self.status = "game_over"
                    self.winner = 'black'
                    self.legal_moves = {}
                elif not has_black_king:
                    self.status = "game_over"
                    self.winner = 'white'
                    self.legal_moves = {}
                elif not moves:
                    if self.variant != 'fog' and ChessEngine.is_in_check(self.board, self.turn, self.hidden_queen):
                        self.status = "game_over"
                        self.winner = 'black' if self.turn == 'white' else 'white'
                    else:
                        self.status = "game_over"
                        self.winner = 'draw'
                    self.legal_moves = {}

rooms = {}


async def send_clash_rejection(
    room: GameRoom,
    color: str,
    action: str,
    reason: str,
    message: str,
) -> None:
    """Send an explicit rejection notice only to the player whose Clash action failed."""
    ws = room.players.get(color)
    if not ws:
        return
    try:
        await ws.send_text(json.dumps({
            'type': 'clash_action_rejected',
            'action': action,
            'reason': reason,
            'message': message,
        }))
    except Exception:
        pass


async def run_clash_loop(room: GameRoom):
    """Server-authoritative real-time tick loop (>= 30 ticks/sec) for Clash Chess."""
    loop_interval = min(TICK_INTERVAL, 1.0 / 40.0)
    last_time = time.monotonic()
    next_tick_at = last_time
    try:
        while room.clash_engine and room.clash_engine.status == 'playing':
            next_tick_at += loop_interval
            sleep_dur = next_tick_at - time.monotonic()
            if sleep_dur > 0.018:
                await asyncio.sleep(sleep_dur * 0.5)
            elif sleep_dur > 0.0:
                await asyncio.sleep(0)
            elif sleep_dur < -0.2:
                next_tick_at = time.monotonic()
            else:
                await asyncio.sleep(0)

            if not room.clash_engine or room.clash_engine.status != 'playing':
                break

            now = time.monotonic()
            dt = min(max(now - last_time, 0.0), 0.1)
            last_time = now

            room.clash_engine.tick(dt)
            for rej in room.clash_engine.pop_rejected_actions():
                await send_clash_rejection(
                    room,
                    rej['color'],
                    rej['action'],
                    rej.get('reason') or 'rejected',
                    rej.get('message') or 'Action refusée.',
                )
            step_clash_bot_in_room(room)
            room.status = room.clash_engine.status
            room.winner = room.clash_engine.winner
            await broadcast_state(room)
    except asyncio.CancelledError:
        pass
    finally:
        if room.clash_task is asyncio.current_task():
            room.clash_task = None


async def run_clock_loop(room: GameRoom):
    """Server-authoritative chess clock loop for timed modes."""
    last_broadcast = time.monotonic()
    try:
        while room.is_clock_active():
            await asyncio.sleep(0.25)
            timed_out = room.sync_active_clock()
            now = time.monotonic()
            if timed_out or (now - last_broadcast) >= 1.0:
                last_broadcast = now
                await broadcast_state(room)
            if timed_out:
                break
    except asyncio.CancelledError:
        pass
    finally:
        if room.clock_task is asyncio.current_task():
            room.clock_task = None


async def run_countdown(room: GameRoom):
    """Run a 3-second (3-2-1) countdown before starting gameplay."""
    try:
        room.countdown_until = time.monotonic() + 3.0
        for sec in (3, 2, 1):
            room.countdown_seconds = sec
            await broadcast_state(room)
            await asyncio.sleep(1.0)

        room.countdown_until = None
        room.countdown_seconds = 0
        if room.variant == 'clash_chess' and room.clash_engine:
            if not room.clash_engine.started and room.clash_engine.status != 'game_over':
                room.clash_engine.start()
                room.status = room.clash_engine.status
                if room.clash_task is None or room.clash_task.done():
                    room.clash_task = asyncio.create_task(run_clash_loop(room))
        else:
            room.last_turn_timestamp = time.monotonic()
            if room.is_clock_active() and (room.clock_task is None or room.clock_task.done()):
                room.clock_task = asyncio.create_task(run_clock_loop(room))
        await broadcast_state(room)
        schedule_bot_move(room)
    except asyncio.CancelledError:
        pass
    finally:
        if room.countdown_task is asyncio.current_task():
            room.countdown_task = None


def maybe_start_countdown(room: GameRoom):
    """Start the 3-2-1 countdown once players are connected and setup is done."""
    if room.in_lobby:
        return
    if room.countdown_started:
        return
    min_players = 1 if room.is_bot_game else 2
    if len(room.players) < min_players:
        return
    if not room.setup_completed():
        return
    if room.status == 'game_over':
        return
    room.countdown_started = True
    room.countdown_until = time.monotonic() + 3.0
    room.countdown_seconds = 3
    if room.countdown_task is None or room.countdown_task.done():
        room.countdown_task = asyncio.create_task(run_countdown(room))


def step_clash_bot_in_room(room: GameRoom) -> bool:
    """Execute one zero-cheat Amateur (~1200 Elo) bot decision inside Clash Chess tick loop."""
    if (
        not room.is_bot_game
        or room.variant != 'clash_chess'
        or not room.clash_engine
        or room.clash_engine.status != 'playing'
        or not room.bot_color
    ):
        return False

    quest_bot_color = room.bot_color
    has_promo = any(
        p.color == quest_bot_color and p.state == 'PROMOTING'
        for p in room.clash_engine.pieces
    )
    if not has_promo and room.clash_engine.elapsed_time + 1e-9 < room.next_clash_bot_action_at:
        return False

    t0 = time.perf_counter()
    # Anti-cheat: consume strictly the sanitized player view (never enemy energy/targets)
    quest_bot_view = room.clash_engine.get_state_for_player(quest_bot_color)
    quest_bot = get_clash_im_bot() if room.bot_level == 'im' else get_clash_bot()
    quest_action = quest_bot.choose_action(quest_bot_view, quest_bot_color)
    think_ms = (time.perf_counter() - t0) * 1000.0
    room.last_bot_think_ms = round(think_ms, 2)

    act_type = quest_action.get('type')
    if act_type == 'promote':
        room.clash_engine.promote_piece(
            quest_bot_color,
            quest_action.get('piece_id', ''),
            quest_action.get('piece', 'q'),
        )
    elif act_type == 'spawn':
        room.clash_engine.spawn_piece(
            quest_bot_color,
            quest_action.get('piece', 'p'),
            int(quest_action.get('row', 0)),
            int(quest_action.get('col', 0)),
        )
    elif act_type == 'move':
        to_sq = quest_action.get('to')
        if isinstance(to_sq, (list, tuple)) and len(to_sq) == 2:
            room.clash_engine.move_piece(
                quest_bot_color,
                quest_action.get('piece_id', ''),
                int(to_sq[0]),
                int(to_sq[1]),
            )

    room.next_clash_bot_action_at = room.clash_engine.elapsed_time + quest_bot.next_decision_delay(
        has_pending_promo=has_promo
    )
    return True


def apply_bot_move_to_room(room: GameRoom) -> bool:
    """Compute and apply one server-side Amateur (~1200 Elo) bot move onto the room."""
    if not room.is_bot_game or room.is_client_bot_game or room.variant == 'clash_chess' or room.status != 'playing' or room.turn != room.bot_color:
        return False
    t_move_start = time.perf_counter()
    flat_moves = [m for lst in room.legal_moves.values() for m in lst]
    if not flat_moves:
        room.update_legal_moves()
        return False

    if room.variant == 'hidden_queen':
        human_color = 'black' if room.bot_color == 'white' else 'white'
        observed_board, _ = room.get_masked_board(room.bot_color)
        is_gm_bot = room.bot_level == 'gm'
        is_im_bot = room.bot_level == 'im'
        if room.bot_hq_tracker is None:
            room.bot_hq_tracker = (
                GMOpponentHQBeliefTracker(room.bot_color)
                if is_gm_bot
                else (
                    AdvancedOpponentHQBeliefTracker(room.bot_color)
                    if is_im_bot
                    else OpponentHQBeliefTracker(room.bot_color)
                )
            )
        room.bot_hq_tracker.sync_with_observed_board(
            observed_board,
            room.hidden_queen_revealed[human_color],
        )
        if is_gm_bot:
            bot = get_dame_cachee_gm_bot()
            chosen_move, promo_piece = bot.choose_move(
                observed_board,
                room.bot_color,
                room.hidden_queen[room.bot_color],
                room.hidden_queen_revealed[room.bot_color],
                room.hidden_queen_revealed[human_color],
                room.bot_hq_tracker.to_grid(),
                en_passant_target=room.en_passant_target,
                castling_rights=room.castling_rights,
                legal_moves=flat_moves,
                max_time_ms=850.0,
                ply_count=max(0, len(room.history) - 1),
                recent_moves=list(getattr(room.bot_hq_tracker, 'recent_moves', ())),
            )
        elif is_im_bot:
            bot = get_dame_cachee_im_bot()
            chosen_move, promo_piece = bot.choose_move(
                observed_board,
                room.bot_color,
                room.hidden_queen[room.bot_color],
                room.hidden_queen_revealed[room.bot_color],
                room.hidden_queen_revealed[human_color],
                room.bot_hq_tracker.to_grid(),
                en_passant_target=room.en_passant_target,
                castling_rights=room.castling_rights,
                legal_moves=flat_moves,
                max_time_ms=850.0,
                ply_count=max(0, len(room.history) - 1),
                recent_moves=list(getattr(room.bot_hq_tracker, 'recent_moves', ())),
            )
        else:
            bot = get_dame_cachee_bot()
            chosen_move, promo_piece = bot.choose_move(
                observed_board,
                room.bot_color,
                room.hidden_queen[room.bot_color],
                room.hidden_queen_revealed[room.bot_color],
                room.hidden_queen_revealed[human_color],
                room.bot_hq_tracker.to_grid(),
                en_passant_target=room.en_passant_target,
                castling_rights=room.castling_rights,
                legal_moves=flat_moves,
                max_time_ms=400.0,
                ply_count=max(0, len(room.history) - 1),
            )
    else:
        bot = get_bataille_bot()
        chosen_move, promo_piece = bot.choose_move(
            room.board,
            room.bot_color,
            room.en_passant_target,
            legal_moves=flat_moves,
            max_time_ms=400.0,
        )
    if not chosen_move:
        return False

    sr, sc = chosen_move['from']
    tr, tc = chosen_move['to']
    moving_piece = room.board[sr][sc]
    target_piece = room.board[tr][tc]
    opp_color = 'black' if room.bot_color == 'white' else 'white'
    room.hq_captured_notice = None

    if chosen_move.get('is_castling'):
        rf_r, rf_c = chosen_move['rook_from']
        rt_r, rt_c = chosen_move['rook_to']
        rook_piece = room.board[rf_r][rf_c]
        room.board[sr][sc] = ''
        room.board[rf_r][rf_c] = ''
        room.board[tr][tc] = moving_piece
        room.board[rt_r][rt_c] = rook_piece
        room.update_castling_rights_for_move(room.bot_color, sr, sc, tr, tc, moving_piece)
        room.en_passant_target = None
    else:
        if target_piece:
            room.pockets[room.bot_color].append(target_piece.upper() if room.bot_color == 'white' else target_piece.lower())
            if room.variant == 'hidden_queen' and room.hidden_queen[opp_color] == [tr, tc]:
                if not room.hidden_queen_revealed[opp_color]:
                    room.hq_captured[opp_color] = True
                    side_label = "des Blancs" if opp_color == 'white' else "des Noirs"
                    room.hq_captured_notice = f"La Dame cachée {side_label} a été capturée !"
                room.hidden_queen[opp_color] = None
                room.hidden_queen_revealed[opp_color] = True
            if room.bot_hq_tracker is not None:
                room.bot_hq_tracker.on_capture_at(
                    tr, tc, was_opp_hq_revealed=room.hidden_queen_revealed[opp_color]
                )
            if target_piece.lower() == 'k':
                room.status = 'game_over'
                room.winner = room.bot_color
        elif chosen_move.get('is_ep'):
            ep_piece = room.board[sr][tc]
            room.pockets[room.bot_color].append(ep_piece.upper() if room.bot_color == 'white' else ep_piece.lower())
            room.board[sr][tc] = ''
            if room.variant == 'hidden_queen' and room.hidden_queen[opp_color] == [sr, tc]:
                if not room.hidden_queen_revealed[opp_color]:
                    room.hq_captured[opp_color] = True
                    side_label = "des Blancs" if opp_color == 'white' else "des Noirs"
                    room.hq_captured_notice = f"La Dame cachée {side_label} a été capturée !"
                room.hidden_queen[opp_color] = None
                room.hidden_queen_revealed[opp_color] = True
            if room.bot_hq_tracker is not None:
                room.bot_hq_tracker.on_capture_at(
                    sr, tc, was_opp_hq_revealed=room.hidden_queen_revealed[opp_color]
                )

        room.board[tr][tc] = moving_piece
        room.board[sr][sc] = ''
        room.update_castling_rights_for_move(room.bot_color, sr, sc, tr, tc, moving_piece)

        if room.variant == 'hidden_queen' and room.hidden_queen[room.bot_color] == [sr, sc]:
            room.hidden_queen[room.bot_color] = [tr, tc]
            if chosen_move.get('hq_reveal'):
                room.hidden_queen_revealed[room.bot_color] = True
                room.board[tr][tc] = 'Q' if room.bot_color == 'white' else 'q'

        if room.board[tr][tc].lower() == 'p' and (tr == 0 or tr == 7):
            room.board[tr][tc] = promo_piece.upper() if room.bot_color == 'white' else promo_piece.lower()
            if room.variant == 'hidden_queen' and room.hidden_queen[room.bot_color] == [tr, tc]:
                room.hidden_queen[room.bot_color] = None
                room.hidden_queen_revealed[room.bot_color] = True

        if moving_piece.lower() == 'p' and abs(tr - sr) == 2:
            room.en_passant_target = [(sr + tr) // 2, sc]
        else:
            room.en_passant_target = None

    room.last_move = {'from': [sr, sc], 'to': [tr, tc]}
    if room.status != 'game_over':
        room.turn = 'black' if room.turn == 'white' else 'white'
        room.last_turn_timestamp = time.monotonic()
    room.record_history_snapshot()
    room.update_legal_moves()
    think_ms = (time.perf_counter() - t_move_start) * 1000.0
    room.last_bot_think_ms = round(think_ms, 1)
    print(f"[BotTiming] variant={room.variant} think_ms={think_ms:.1f}", flush=True)
    return True


async def run_bot_turn(room: GameRoom):
    """Execute the server-side bot's move immediately with adaptive <=150ms pacing."""
    try:
        if (
            not room.is_bot_game
            or room.is_client_bot_game
            or room.variant == 'clash_chess'
            or room.in_lobby
            or room.status != 'playing'
            or not room.setup_completed()
            or room.is_in_countdown()
            or room.turn != room.bot_color
        ):
            return
        if room.sync_active_clock():
            await broadcast_state(room)
            return
        if apply_bot_move_to_room(room):
            think_sec = (room.last_bot_think_ms or 0.0) / 1000.0
            remaining_delay = max(0.0, 0.15 - think_sec)
            if remaining_delay > 0.0:
                await asyncio.sleep(remaining_delay)
            await broadcast_state(room)
    except asyncio.CancelledError:
        pass
    finally:
        if room.bot_task is asyncio.current_task():
            room.bot_task = None


def schedule_bot_move(room: GameRoom):
    """Trigger the server-side bot move loop if it is currently the bot's turn."""
    if (
        not room.is_bot_game
        or room.is_client_bot_game
        or room.variant == 'clash_chess'
        or room.in_lobby
        or room.status != 'playing'
        or not room.setup_completed()
        or room.is_in_countdown()
        or room.turn != room.bot_color
    ):
        return
    if room.bot_task is None or room.bot_task.done():
        room.bot_task = asyncio.create_task(run_bot_turn(room))


def validate_and_apply_move(room: GameRoom, active_color: str, m_in: dict, auto_promo_piece: str = None) -> bool:
    """Validate m_in against room.legal_moves and apply it authoritatively."""
    if not isinstance(m_in, dict):
        return False
    from_val = m_in.get('from')
    if from_val == 'drop':
        key = f"drop_{m_in.get('piece')}"
    elif isinstance(from_val, list) and len(from_val) == 2:
        key = f"{from_val[0]},{from_val[1]}"
    else:
        return False

    valid_move = None
    if key in room.legal_moves:
        for cand in room.legal_moves[key]:
            if cand['to'] == m_in.get('to'):
                if from_val == 'drop':
                    if cand.get('piece') == m_in.get('piece'):
                        valid_move = cand
                        break
                else:
                    valid_move = cand
                    break

    if not valid_move:
        return False

    m = valid_move
    if m['from'] == 'drop':
        p_type = m['piece']
        if p_type not in room.pockets[active_color]:
            return False
        room.hq_captured_notice = None
        room.board[m['to'][0]][m['to'][1]] = p_type
        room.pockets[active_color].remove(p_type)
        room.en_passant_target = None
        room.last_move = {'from': 'drop', 'to': list(m['to'])}
        room.turn = 'black' if room.turn == 'white' else 'white'
        room.last_turn_timestamp = time.monotonic()
        room.record_history_snapshot()
    else:
        sr, sc = m['from']
        tr, tc = m['to']
        moving_piece = room.board[sr][sc]
        target_piece = room.board[tr][tc]

        if m.get('is_castling'):
            rf_r, rf_c = m['rook_from']
            rt_r, rt_c = m['rook_to']
            rook_piece = room.board[rf_r][rf_c]
            room.hq_captured_notice = None
            room.board[sr][sc] = ''
            room.board[rf_r][rf_c] = ''
            room.board[tr][tc] = moving_piece
            room.board[rt_r][rt_c] = rook_piece
            room.update_castling_rights_for_move(active_color, sr, sc, tr, tc, moving_piece)
            room.en_passant_target = None
        else:
            opp_color = 'black' if active_color == 'white' else 'white'
            room.hq_captured_notice = None
            if target_piece:
                room.pockets[active_color].append(target_piece.upper() if active_color == 'white' else target_piece.lower())
                if room.variant == 'hidden_queen' and room.hidden_queen[opp_color] == [tr, tc]:
                    if not room.hidden_queen_revealed[opp_color]:
                        room.hq_captured[opp_color] = True
                        side_label = "des Blancs" if opp_color == 'white' else "des Noirs"
                        room.hq_captured_notice = f"La Dame cachée {side_label} a été capturée !"
                    room.hidden_queen[opp_color] = None
                    room.hidden_queen_revealed[opp_color] = True
                if target_piece.lower() == 'k' and room.variant != 'antichess':
                    room.status = "game_over"
                    room.winner = active_color
            elif m.get('is_ep'):
                ep_piece = room.board[sr][tc]
                room.pockets[active_color].append(ep_piece.upper() if active_color == 'white' else ep_piece.lower())
                room.board[sr][tc] = ''
                if room.variant == 'hidden_queen' and room.hidden_queen[opp_color] == [sr, tc]:
                    if not room.hidden_queen_revealed[opp_color]:
                        room.hq_captured[opp_color] = True
                        side_label = "des Blancs" if opp_color == 'white' else "des Noirs"
                        room.hq_captured_notice = f"La Dame cachée {side_label} a été capturée !"
                    room.hidden_queen[opp_color] = None
                    room.hidden_queen_revealed[opp_color] = True

            room.board[tr][tc] = moving_piece
            room.board[sr][sc] = ''
            room.update_castling_rights_for_move(active_color, sr, sc, tr, tc, moving_piece)

            if moving_piece.lower() == 'p' and abs(tr - sr) == 2:
                room.en_passant_target = [(sr + tr) // 2, sc]
            else:
                room.en_passant_target = None

            if room.variant == 'hidden_queen':
                if room.hidden_queen[active_color] == [sr, sc]:
                    room.hidden_queen[active_color] = [tr, tc]
                    if m.get('hq_reveal'):
                        room.hidden_queen_revealed[active_color] = True
                        room.board[tr][tc] = 'Q' if active_color == 'white' else 'q'

        room.last_move = {'from': [sr, sc], 'to': [tr, tc]}

        if room.status != "game_over" and room.board[tr][tc].lower() == 'p' and (tr == 0 or tr == 7):
            if auto_promo_piece is not None:
                chosen = auto_promo_piece.upper() if isinstance(auto_promo_piece, str) else 'Q'
                if chosen not in ('Q', 'R', 'B', 'N'):
                    chosen = 'Q'
                room.board[tr][tc] = chosen if active_color == 'white' else chosen.lower()
                if room.variant == 'hidden_queen' and room.hidden_queen[active_color] == [tr, tc]:
                    room.hidden_queen[active_color] = None
                    room.hidden_queen_revealed[active_color] = True
                room.turn = 'black' if room.turn == 'white' else 'white'
                room.last_turn_timestamp = time.monotonic()
                room.record_history_snapshot()
            else:
                room.status = "awaiting_promotion"
                room.promotion_pending = {'to': [tr, tc], 'color': active_color}
        else:
            if room.status != "game_over":
                room.turn = 'black' if room.turn == 'white' else 'white'
                room.last_turn_timestamp = time.monotonic()
            room.record_history_snapshot()

        if (
            room.bot_hq_tracker is not None
            and room.variant == 'hidden_queen'
            and active_color != room.bot_color
            and not m.get('is_castling')
        ):
            if isinstance(room.bot_hq_tracker, (AdvancedOpponentHQBeliefTracker, GMOpponentHQBeliefTracker)):
                obs_after, _ = room.get_masked_board(room.bot_color)
                room.bot_hq_tracker.on_opponent_move(
                    sr,
                    sc,
                    tr,
                    tc,
                    revealed_flag=bool(m.get('hq_reveal')),
                    is_promotion=(room.status == 'awaiting_promotion'),
                    is_capture=bool(target_piece or m.get('is_ep')),
                    board_after=obs_after,
                    ply_count=max(0, len(room.history) - 1),
                )
            else:
                room.bot_hq_tracker.on_opponent_move(
                    sr,
                    sc,
                    tr,
                    tc,
                    revealed_flag=bool(m.get('hq_reveal')),
                    is_promotion=(room.status == 'awaiting_promotion'),
                    is_capture=bool(target_piece or m.get('is_ep')),
                )

    room.update_legal_moves()
    return True


@app.websocket("/ws/{room_id}/{player_color}")
async def websocket_endpoint(websocket: WebSocket, room_id: str, player_color: str):
    await websocket.accept()
    if room_id not in rooms:
        rooms[room_id] = GameRoom(room_id, 'classic')
    room = rooms[room_id]

    if player_color in ('guest', 'auto'):
        if room.guest_color not in room.players:
            player_color = room.guest_color
        elif room.host_color not in room.players:
            player_color = room.host_color
        else:
            player_color = 'black' if 'white' in room.players else 'white'
    elif player_color not in ('white', 'black'):
        player_color = 'black' if 'white' in room.players else 'white'
    elif player_color in room.players and room.players[player_color] is not websocket:
        other = 'black' if player_color == 'white' else 'white'
        if other not in room.players:
            player_color = other

    room.players[player_color] = websocket
    if room.leader_ws is None or room.leader_ws not in room.players.values():
        room.leader_ws = websocket

    room.update_legal_moves()
    maybe_start_countdown(room)
    await broadcast_state(room)
    schedule_bot_move(room)

    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
            except Exception:
                continue
            if not isinstance(message, dict):
                continue
            
            msg_type = message.get('type')
            active_color = next((c for c, s in room.players.items() if s is websocket), player_color)

            if msg_type == 'lobby_config':
                if room.in_lobby and room.is_leader(websocket):
                    new_variant = message.get('variant')
                    if new_variant in VALID_VARIANTS:
                        room.variant = new_variant
                    try:
                        new_clock = int(message.get('clock', 0))
                    except (TypeError, ValueError):
                        new_clock = 0
                    room.clock_seconds = new_clock if (room.variant != 'clash_chess' and new_clock in (180, 300)) else None
                    new_color = message.get('leader_color')
                    if new_color in ('white', 'black', 'random'):
                        room.leader_color_choice = new_color
                    room.leader_launched = False
                    room.guest_ready = False
                    await broadcast_state(room)
                continue

            if msg_type == 'lobby_launch':
                if room.in_lobby and room.is_leader(websocket) and len(room.players) >= 2:
                    room.leader_launched = True
                    room.guest_ready = False
                    await broadcast_state(room)
                continue

            if msg_type == 'lobby_guest_ready':
                if room.in_lobby and not room.is_leader(websocket) and room.leader_launched and len(room.players) >= 2:
                    room.guest_ready = True
                    room.start_match_from_lobby()
                    maybe_start_countdown(room)
                    await broadcast_state(room)
                continue

            if msg_type == 'return_to_lobby':
                cur_status = room.clash_engine.status if (room.variant == 'clash_chess' and room.clash_engine) else room.status
                if not room.in_lobby and cur_status == 'game_over' and room.is_leader(websocket):
                    room.enter_lobby()
                    await broadcast_state(room)
                continue

            if msg_type == 'request_rematch':
                cur_status = room.clash_engine.status if (room.variant == 'clash_chess' and room.clash_engine) else room.status
                if not room.in_lobby and cur_status == 'game_over' and active_color in ('white', 'black'):
                    if room.is_bot_game:
                        room.start_rematch_with_choice(websocket, room.leader_color_choice)
                        maybe_start_countdown(room)
                        await broadcast_state(room)
                        continue
                    room.rematch_requests.add(active_color)
                    if len(room.rematch_requests) >= 2 and 'white' in room.players and 'black' in room.players:
                        cur_winner = room.clash_engine.winner if (room.variant == 'clash_chess' and room.clash_engine) else room.winner
                        if cur_winner in ('white', 'black'):
                            room.rematch_chooser = 'black' if cur_winner == 'white' else 'white'
                        else:
                            room.start_rematch_with_choice(None, 'random')
                            maybe_start_countdown(room)
                    await broadcast_state(room)
                continue

            if msg_type == 'rematch_choose_color':
                cur_status = room.clash_engine.status if (room.variant == 'clash_chess' and room.clash_engine) else room.status
                if not room.in_lobby and cur_status == 'game_over' and room.rematch_chooser == active_color:
                    chosen_color = message.get('color')
                    if chosen_color in ('white', 'black', 'random'):
                        room.start_rematch_with_choice(websocket, chosen_color)
                        maybe_start_countdown(room)
                        await broadcast_state(room)
                continue

            if room.in_lobby:
                continue

            if room.variant == 'clash_chess' and room.clash_engine:
                if msg_type in ('clash_spawn', 'clash_move', 'clash_promote'):
                    if msg_type in ('clash_spawn', 'clash_move') and room.is_in_countdown():
                        await send_clash_rejection(
                            room,
                            active_color,
                            msg_type,
                            'countdown',
                            'Patientez jusqu’à la fin du compte à rebours.',
                        )
                        continue
                    valid_payload = True
                    payload = {}
                    if msg_type == 'clash_spawn':
                        piece_type = message.get('piece')
                        try:
                            row = int(message.get('row'))
                            col = int(message.get('col'))
                        except (TypeError, ValueError):
                            valid_payload = False
                        else:
                            if isinstance(piece_type, str):
                                payload = {'piece': piece_type, 'row': row, 'col': col}
                            else:
                                valid_payload = False
                    elif msg_type == 'clash_move':
                        piece_id = message.get('piece_id')
                        to_pos = message.get('to')
                        if (
                            isinstance(piece_id, str)
                            and isinstance(to_pos, list)
                            and len(to_pos) == 2
                        ):
                            try:
                                tr = int(to_pos[0])
                                tc = int(to_pos[1])
                            except (TypeError, ValueError):
                                valid_payload = False
                            else:
                                payload = {'piece_id': piece_id, 'to': [tr, tc]}
                        else:
                            valid_payload = False
                    elif msg_type == 'clash_promote':
                        piece_id = message.get('piece_id')
                        chosen = message.get('piece')
                        if isinstance(piece_id, str) and isinstance(chosen, str):
                            payload = {'piece_id': piece_id, 'piece': chosen}
                        else:
                            valid_payload = False

                    if not valid_payload:
                        await send_clash_rejection(
                            room,
                            active_color,
                            msg_type,
                            'invalid_payload',
                            'Paramètres de commande invalides.',
                        )
                        continue

                    room.clash_engine.enqueue_action(active_color, msg_type, payload)
                    if room.clash_task is None or room.clash_task.done():
                        results = room.clash_engine.process_input_queue()
                        any_ok = any(res['ok'] for res in results)
                        for rej in room.clash_engine.pop_rejected_actions():
                            await send_clash_rejection(
                                room,
                                rej['color'],
                                rej['action'],
                                rej.get('reason') or 'rejected',
                                rej.get('message') or 'Action refusée.',
                            )
                        if any_ok:
                            await broadcast_state(room)
                elif msg_type == 'resign':
                    if room.clash_engine.status != 'game_over':
                        if room.clash_engine.input_queue:
                            room.clash_engine.process_input_queue()
                            for rej in room.clash_engine.pop_rejected_actions():
                                await send_clash_rejection(
                                    room,
                                    rej['color'],
                                    rej['action'],
                                    rej.get('reason') or 'rejected',
                                    rej.get('message') or 'Action refusée.',
                                )
                        room.clash_engine.resign(active_color)
                        room.status = room.clash_engine.status
                        room.winner = room.clash_engine.winner
                        if room.clash_task and not room.clash_task.done():
                            room.clash_task.cancel()
                        await broadcast_state(room)
                continue
            
            if msg_type == 'move':
                if room.is_in_countdown():
                    await broadcast_state(room)
                    continue
                if room.sync_active_clock():
                    await broadcast_state(room)
                    continue
                if room.turn == active_color and room.status == "playing":
                    m_in = message.get('move', {})
                    if not validate_and_apply_move(room, active_color, m_in):
                        await broadcast_state(room)
                        continue
                    await broadcast_state(room)
                    schedule_bot_move(room)

            elif msg_type == 'bot_move':
                if room.is_in_countdown():
                    await broadcast_state(room)
                    continue
                if room.sync_active_clock():
                    await broadcast_state(room)
                    continue
                if room.is_client_bot_game and room.turn == room.bot_color and room.status == "playing":
                    m_in = message.get('move', {})
                    promo_choice = message.get('promotion', 'Q')
                    if not validate_and_apply_move(room, room.bot_color, m_in, auto_promo_piece=promo_choice):
                        await broadcast_state(room)
                        continue
                    await broadcast_state(room)
                    
            elif msg_type == 'promote':
                if room.status == "awaiting_promotion" and room.promotion_pending and room.promotion_pending['color'] == active_color:
                    if room.sync_active_clock():
                        await broadcast_state(room)
                        continue
                    tr, tc = room.promotion_pending['to']
                    chosen = message.get('piece', 'Q')
                    if chosen.upper() not in ['Q', 'R', 'B', 'N']:
                        chosen = 'Q'
                    room.board[tr][tc] = chosen.upper() if active_color == 'white' else chosen.lower()
                    if room.variant == 'hidden_queen' and room.hidden_queen[active_color] == [tr, tc]:
                        room.hidden_queen[active_color] = None
                        room.hidden_queen_revealed[active_color] = True
                    if room.bot_hq_tracker is not None and active_color != room.bot_color:
                        room.bot_hq_tracker.on_capture_at(tr, tc, was_opp_hq_revealed=False)
                    room.status = "playing"
                    room.promotion_pending = None
                    room.turn = 'black' if room.turn == 'white' else 'white'
                    room.last_turn_timestamp = time.monotonic()
                    room.record_history_snapshot()
                    room.update_legal_moves()
                    await broadcast_state(room)
                    schedule_bot_move(room)
                    
            elif msg_type == 'hidden_queen_setup':
                if room.variant == 'hidden_queen' and not room.hq_setup_locked and not room.hidden_queen[active_color]:
                    pos = message.get('pos')
                    if isinstance(pos, list) and len(pos) == 2:
                        r, c = pos
                        if 0 <= r < 8 and 0 <= c < 8:
                            piece = room.board[r][c]
                            is_own_pawn = (piece == 'P' if active_color == 'white' else piece == 'p')
                            if is_own_pawn:
                                room.hidden_queen[active_color] = [r, c]
                                if room.is_bot_game and room.bot_color and not room.hidden_queen[room.bot_color]:
                                    if room.bot_level == 'gm':
                                        room.hidden_queen[room.bot_color] = get_dame_cachee_gm_bot().choose_host_pawn(
                                            room.bot_color,
                                            recent_cols=room.gm_hq_recent_cols,
                                        )
                                    elif room.bot_level == 'im':
                                        room.hidden_queen[room.bot_color] = choose_im_hidden_queen_pawn(room.bot_color)
                                    else:
                                        room.hidden_queen[room.bot_color] = choose_hidden_queen_pawn(room.bot_color)
                                if room.hidden_queen['white'] is not None and room.hidden_queen['black'] is not None:
                                    room.hq_setup_locked = True
                                if room.setup_completed() and not room.history:
                                    room.record_history_snapshot()
                                room.update_legal_moves()
                                maybe_start_countdown(room)
                                await broadcast_state(room)
                    
            elif msg_type == 'bataille_place':
                if room.variant == 'bataille' and not room.bataille_ready[active_color]:
                    allowed_ranks = [4, 5, 6, 7] if active_color == 'white' else [0, 1, 2, 3]
                    new_board = message.get('board')
                    new_bench = message.get('bench')
                    if isinstance(new_board, list) and len(new_board) == 8 and isinstance(new_bench, list):
                        for r in allowed_ranks:
                            if isinstance(new_board[r], list) and len(new_board[r]) == 8:
                                for c in range(8):
                                    val = new_board[r][c]
                                    if val == '' or (active_color == 'white' and val.isupper()) or (active_color == 'black' and val.islower()):
                                        room.board[r][c] = val
                        room.bataille_bench[active_color] = [p for p in new_bench if (active_color == 'white' and p.isupper()) or (active_color == 'black' and p.islower())]
                        await broadcast_state(room)
                    
            elif msg_type == 'bataille_ready':
                if room.variant == 'bataille' and not room.bataille_ready[active_color]:
                    if len(room.bataille_bench[active_color]) == 0:
                        king_char = 'K' if active_color == 'white' else 'k'
                        allowed_ranks = range(4, 8) if active_color == 'white' else range(0, 4)
                        has_king = any(room.board[r][c] == king_char for r in allowed_ranks for c in range(8))
                        if has_king:
                            room.bataille_ready[active_color] = True
                            if room.setup_completed() and not room.history:
                                room.record_history_snapshot()
                            room.update_legal_moves()
                            maybe_start_countdown(room)
                            await broadcast_state(room)

            elif msg_type == 'resign':
                if room.status in ["playing", "awaiting_promotion"]:
                    room.status = "game_over"
                    room.winner = 'black' if active_color == 'white' else 'white'
                    room.win_reason = 'resign'
                    room.legal_moves = {}
                    await broadcast_state(room)

    except WebSocketDisconnect:
        disc_color = next((c for c, s in room.players.items() if s is websocket), player_color)
        if room.players.get(disc_color) == websocket:
            room.players.pop(disc_color, None)
        if room.leader_ws is websocket:
            room.leader_ws = next(iter(room.players.values()), None)
        if room.in_lobby:
            room.leader_launched = False
            room.guest_ready = False
        if room.players:
            await broadcast_state(room)

async def broadcast_state(room):
    countdown_val = room.countdown_seconds if room.is_in_countdown() else 0
    rematch_list = sorted(room.rematch_requests)
    lobby_cfg = {
        'variant': room.variant,
        'clock': room.clock_seconds or 0,
        'leader_color': room.leader_color_choice,
    }

    if room.in_lobby:
        for color, ws in list(room.players.items()):
            try:
                state = {
                    'type': 'state_update',
                    'in_lobby': True,
                    'is_leader': room.is_leader(ws),
                    'players_count': len(room.players),
                    'assigned_color': color,
                    'variant': room.variant,
                    'lobby_config': lobby_cfg,
                    'leader_launched': room.leader_launched,
                    'guest_ready': room.guest_ready,
                    'rematch_chooser': None,
                    'status': 'lobby',
                    'winner': None,
                    'turn': None,
                    'countdown': 0,
                    'rematch_requests': [],
                }
                await ws.send_text(json.dumps(state))
            except Exception:
                pass
        return

    if room.variant == 'clash_chess' and room.clash_engine:
        for color, ws in list(room.players.items()):
            try:
                state = {
                    'type': 'state_update',
                    'in_lobby': False,
                    'is_bot_game': room.is_bot_game,
                    'is_client_bot_game': False,
                    'bot_level': room.bot_level if room.is_bot_game else None,
                    'bot_color': room.bot_color,
                    'last_bot_think_ms': room.last_bot_think_ms,
                    'is_leader': room.is_leader(ws),
                    'lobby_config': lobby_cfg,
                    'leader_launched': room.leader_launched,
                    'guest_ready': room.guest_ready,
                    'rematch_chooser': room.rematch_chooser,
                    'players_count': 2 if room.is_bot_game else len(room.players),
                    'assigned_color': color,
                    'variant': 'clash_chess',
                    'status': room.clash_engine.status,
                    'winner': room.clash_engine.winner,
                    'win_reason': room.clash_engine.win_reason,
                    'turn': None,
                    'countdown': countdown_val,
                    'rematch_requests': rematch_list,
                    'clash': room.clash_engine.get_state_for_player(color),
                }
                await ws.send_text(json.dumps(state))
            except Exception:
                pass
        return

    bot_turn_payload = None
    if (
        room.is_client_bot_game
        and room.status == 'playing'
        and room.turn == room.bot_color
        and not countdown_val
    ):
        bot_board, bot_vision = room.get_masked_board(room.bot_color)
        bot_turn_payload = {
            'variant': room.variant,
            'bot_color': room.bot_color,
            'bot_level': room.bot_level,
            'turn': room.turn,
            'board': bot_board,
            'vision_map': bot_vision,
            'pockets': room.pockets,
            'castling_rights': room.castling_rights,
            'en_passant_target': room.en_passant_target,
            'legal_moves': room.legal_moves,
            'ply_count': max(0, len(room.history) - 1),
        }

    for color, ws in list(room.players.items()):
        try:
            board_to_send, vision_map = room.get_masked_board(color)
            visible_last_move = room.last_move
            if room.variant == 'fog' and room.status != 'game_over' and room.last_move and vision_map:
                lm_to = room.last_move.get('to')
                lm_from = room.last_move.get('from')
                to_vis = bool(lm_to and vision_map[lm_to[0]][lm_to[1]])
                from_vis = bool(isinstance(lm_from, list) and vision_map[lm_from[0]][lm_from[1]])
                if not (to_vis or from_vis):
                    visible_last_move = None

            state = {
                'type': 'state_update',
                'in_lobby': False,
                'is_bot_game': room.is_bot_game,
                'is_client_bot_game': room.is_client_bot_game,
                'bot_level': room.bot_level if room.is_bot_game else None,
                'bot_color': room.bot_color,
                'bot_turn_payload': bot_turn_payload,
                'last_bot_think_ms': room.last_bot_think_ms,
                'is_leader': room.is_leader(ws),
                'lobby_config': lobby_cfg,
                'leader_launched': room.leader_launched,
                'guest_ready': room.guest_ready,
                'rematch_chooser': room.rematch_chooser,
                'players_count': 2 if room.is_bot_game else len(room.players),
                'assigned_color': color,
                'board': board_to_send,
                'vision_map': vision_map,
                'turn': room.turn,
                'variant': room.variant,
                'pockets': room.pockets,
                'bataille_ready': room.bataille_ready,
                'bataille_bench': room.bataille_bench[color] if room.variant == 'bataille' else [],
                'legal_moves': room.legal_moves if (room.turn == color and not countdown_val) else {},
                'status': room.status,
                'winner': room.winner,
                'win_reason': room.win_reason,
                'hq_chosen': bool(room.hq_setup_locked or room.hidden_queen[color] is not None) if room.variant == 'hidden_queen' else True,
                'hq_captured': room.hq_captured if room.variant == 'hidden_queen' else None,
                'hq_captured_notice': room.hq_captured_notice if room.variant == 'hidden_queen' else None,
                'my_hidden_queen': room.hidden_queen[color] if room.variant == 'hidden_queen' else None,
                'last_move': visible_last_move,
                'in_check': room.in_check,
                'clocks': room.clocks,
                'clock_active_turn': room.turn if room.is_clock_active() else None,
                'countdown': countdown_val,
                'rematch_requests': rematch_list,
                'history': room.history if room.status == 'game_over' else None,
            }
                        
            await ws.send_text(json.dumps(state))
        except Exception:
            pass

@app.post("/create_room")
async def create_room(variant: str = 'classic', color: str = 'random', clock: int = 0, lobby: bool = True, bot: bool = False, bot_level: str = 'amateur'):
    room_id = str(uuid.uuid4())[:8]
    if color in ('white', 'black'):
        host_color = color
    else:
        host_color = random.choice(['white', 'black'])
    clock_seconds = clock if clock in (180, 300) else 0
    leader_choice = color if color in ('white', 'black', 'random') else 'random'
    is_bot_game = bool(bot and variant in BOT_VARIANTS)
    effective_lobby = False if is_bot_game else lobby
    resolved_bot_level = bot_level if bot_level in VALID_BOT_LEVELS else 'amateur'
    if variant == 'hidden_queen' and resolved_bot_level not in ('amateur', 'im', 'gm'):
        resolved_bot_level = 'amateur'
    if variant == 'clash_chess' and resolved_bot_level not in ('amateur', 'im'):
        resolved_bot_level = 'amateur'
    rooms[room_id] = GameRoom(
        room_id,
        variant,
        host_color=host_color,
        clock_seconds=clock_seconds,
        in_lobby=effective_lobby,
        leader_color_choice=leader_choice,
        is_bot_game=is_bot_game,
        bot_level=resolved_bot_level,
    )
    return {
        "room_id": room_id,
        "host_color": host_color,
        "guest_color": rooms[room_id].guest_color,
        "clock": rooms[room_id].clock_seconds or 0,
        "in_lobby": rooms[room_id].in_lobby,
        "is_bot_game": rooms[room_id].is_bot_game,
        "is_client_bot_game": rooms[room_id].is_client_bot_game,
        "bot_level": rooms[room_id].bot_level if rooms[room_id].is_bot_game else None,
    }

@app.get("/room_info/{room_id}")
async def get_room_info(room_id: str):
    room = rooms.get(room_id)
    if not room:
        return {"exists": False}
    return {
        "exists": True,
        "variant": room.variant,
        "host_color": room.host_color,
        "guest_color": room.guest_color,
    }

@app.get("/")
@app.get("/index.html")
async def serve_index():
    return FileResponse(BASE_DIR / "index.html", headers={"Cache-Control": "no-cache"})

@app.get("/style.css")
async def serve_css():
    return FileResponse(BASE_DIR / "style.css", media_type="text/css", headers={"Cache-Control": "no-cache"})

@app.get("/game_logic.js")
async def serve_js():
    return FileResponse(BASE_DIR / "game_logic.js", media_type="application/javascript", headers={"Cache-Control": "no-cache"})

@app.get("/fairy_worker.js")
async def serve_fairy_worker():
    return FileResponse(
        BASE_DIR / "fairy_worker.js",
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    )

@app.get("/static/fairy/{filename}")
async def serve_fairy_static(filename: str):
    media_type = FAIRY_ALLOWED_FILES.get(filename)
    if not media_type:
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        BASE_DIR / "static" / "fairy" / filename,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=86400",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    )

@app.get("/static/fairy-st/{filename}")
async def serve_fairy_st_static(filename: str):
    media_type = FAIRY_ST_ALLOWED_FILES.get(filename)
    if not media_type:
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        BASE_DIR / "static" / "fairy-st" / filename,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=86400",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    )

@app.get("/profil_blanc_noir/{filepath:path}")
async def serve_bot_avatar(filepath: str):
    if not filepath or ".." in filepath or "\\" in filepath or filepath.startswith("/"):
        raise HTTPException(status_code=404, detail="File not found")

    rel_path = Path(filepath)
    ext = rel_path.suffix.lower()
    media_type = BOT_MEDIA_MIME_TYPES.get(ext)
    if not media_type:
        raise HTTPException(status_code=404, detail="File not found")

    profil_root = (BASE_DIR / "profil_blanc_noir").resolve()
    candidates = [profil_root / rel_path]
    if len(rel_path.parts) == 1:
        candidates.append(profil_root / "3D_logo" / rel_path)

    target_file = None
    for cand in candidates:
        resolved = cand.resolve()
        if resolved.is_relative_to(profil_root) and resolved.is_file():
            target_file = resolved
            break

    if target_file is None:
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        target_file,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=86400",
            "Cross-Origin-Resource-Policy": "same-origin",
        },
    )

@app.get("/icone_site.png")
async def serve_favicon():
    return FileResponse(BASE_DIR / "icone_site.png", media_type="image/png")

@app.get("/fond_img_bn.png")
async def serve_background():
    return FileResponse(BASE_DIR / "fond_img_bn.png", media_type="image/png")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print("=" * 72, flush=True)
    print(f"  Serveur Chess Multi-Variantes demarre sur : http://127.0.0.1:{port}", flush=True)
    print(f"  Ouvrez cette URL dans votre navigateur (ne pas ouvrir index.html via file://)", flush=True)
    print("=" * 72, flush=True)
    uvicorn.run("app:app", host="0.0.0.0", port=port)
