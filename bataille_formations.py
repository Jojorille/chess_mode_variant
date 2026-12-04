"""Strategic deployment formations for Bataille Chess (10 White, 10 Black)."""

import random
from typing import List, Optional, Tuple


# Each piece tuple is (piece_char, row, col)
# Board coordinates: row 0 = rank 8 (Black back rank), row 7 = rank 1 (White back rank).
# White half-board: rows 4..7 ; Black half-board: rows 0..3.

WHITE_FORMATIONS = [
    {
        "name": "Roque court classique",
        "style": "kingside_castle_center",
        "pieces": [
            ("K", 7, 6), ("R", 7, 5), ("R", 7, 0), ("Q", 7, 3),
            ("B", 5, 3), ("B", 5, 4), ("N", 5, 2), ("N", 5, 5),
            ("P", 6, 0), ("P", 6, 1), ("P", 6, 2), ("P", 4, 3),
            ("P", 4, 4), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Roque long & assaut roi",
        "style": "queenside_castle_attack",
        "pieces": [
            ("K", 7, 2), ("R", 7, 3), ("R", 7, 7), ("Q", 6, 3),
            ("B", 5, 4), ("B", 6, 4), ("N", 5, 2), ("N", 5, 5),
            ("P", 6, 0), ("P", 6, 1), ("P", 6, 2), ("P", 4, 3),
            ("P", 4, 4), ("P", 6, 5), ("P", 5, 6), ("P", 5, 7),
        ],
    },
    {
        "name": "Double fianchetto",
        "style": "double_fianchetto",
        "pieces": [
            ("K", 7, 6), ("R", 7, 5), ("R", 7, 0), ("Q", 7, 3),
            ("B", 6, 1), ("B", 6, 6), ("N", 6, 3), ("N", 6, 4),
            ("P", 6, 0), ("P", 5, 1), ("P", 5, 2), ("P", 4, 3),
            ("P", 4, 4), ("P", 6, 5), ("P", 5, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Fianchetto roi & batterie Dame-Tour",
        "style": "king_fianchetto_battery",
        "pieces": [
            ("K", 7, 6), ("R", 7, 3), ("R", 7, 0), ("Q", 5, 3),
            ("B", 6, 6), ("B", 5, 4), ("N", 5, 2), ("N", 6, 4),
            ("P", 5, 0), ("P", 6, 1), ("P", 4, 2), ("P", 6, 2),
            ("P", 4, 4), ("P", 6, 5), ("P", 5, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Forteresse centrale",
        "style": "central_fortress",
        "pieces": [
            ("K", 7, 6), ("R", 7, 5), ("R", 7, 1), ("Q", 6, 4),
            ("B", 5, 1), ("B", 5, 2), ("N", 6, 3), ("N", 5, 5),
            ("P", 6, 0), ("P", 5, 0), ("P", 4, 2), ("P", 4, 3),
            ("P", 5, 4), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Batterie Dame-Fou diagonale",
        "style": "queen_bishop_diagonal",
        "pieces": [
            ("K", 7, 6), ("R", 7, 4), ("R", 7, 0), ("Q", 6, 2),
            ("B", 5, 1), ("B", 5, 4), ("N", 5, 2), ("N", 5, 5),
            ("P", 6, 0), ("P", 6, 1), ("P", 4, 3), ("P", 5, 3),
            ("P", 4, 4), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Roque long & tours doublées",
        "style": "queenside_doubled_rooks",
        "pieces": [
            ("K", 7, 1), ("R", 7, 4), ("R", 6, 4), ("Q", 7, 3),
            ("B", 5, 2), ("B", 5, 3), ("N", 6, 3), ("N", 5, 5),
            ("P", 6, 0), ("P", 6, 1), ("P", 6, 2), ("P", 4, 3),
            ("P", 4, 5), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Fianchetto dame & pression centrale",
        "style": "queen_fianchetto_center",
        "pieces": [
            ("K", 7, 6), ("R", 7, 5), ("R", 7, 2), ("Q", 6, 3),
            ("B", 6, 1), ("B", 5, 5), ("N", 5, 2), ("N", 5, 4),
            ("P", 6, 0), ("P", 5, 1), ("P", 4, 2), ("P", 4, 4),
            ("P", 6, 4), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Attaque de flanc & tours connectées",
        "style": "flank_connected_rooks",
        "pieces": [
            ("K", 7, 6), ("R", 7, 4), ("R", 7, 3), ("Q", 5, 1),
            ("B", 5, 4), ("B", 6, 6), ("N", 5, 2), ("N", 5, 5),
            ("P", 5, 0), ("P", 4, 1), ("P", 4, 2), ("P", 4, 3),
            ("P", 5, 3), ("P", 6, 5), ("P", 5, 6), ("P", 6, 7),
        ],
    },
    {
        "name": "Structure hérisson solide",
        "style": "hedgehog_solid",
        "pieces": [
            ("K", 7, 6), ("R", 7, 5), ("R", 7, 0), ("Q", 6, 3),
            ("B", 6, 1), ("B", 6, 2), ("N", 5, 4), ("N", 5, 5),
            ("P", 5, 0), ("P", 5, 1), ("P", 4, 2), ("P", 4, 3),
            ("P", 4, 4), ("P", 6, 5), ("P", 6, 6), ("P", 6, 7),
        ],
    },
]


BLACK_FORMATIONS = [
    {
        "name": "Roque court classique (Noirs)",
        "style": "kingside_castle_center",
        "pieces": [
            ("k", 0, 6), ("r", 0, 5), ("r", 0, 0), ("q", 0, 3),
            ("b", 2, 3), ("b", 2, 4), ("n", 2, 2), ("n", 2, 5),
            ("p", 1, 0), ("p", 1, 1), ("p", 1, 2), ("p", 3, 3),
            ("p", 3, 4), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Roque long & contre-jeu roi (Noirs)",
        "style": "queenside_castle_attack",
        "pieces": [
            ("k", 0, 2), ("r", 0, 3), ("r", 0, 7), ("q", 1, 3),
            ("b", 2, 4), ("b", 1, 4), ("n", 2, 2), ("n", 2, 5),
            ("p", 1, 0), ("p", 1, 1), ("p", 1, 2), ("p", 3, 3),
            ("p", 3, 4), ("p", 1, 5), ("p", 2, 6), ("p", 2, 7),
        ],
    },
    {
        "name": "Double fianchetto (Noirs)",
        "style": "double_fianchetto",
        "pieces": [
            ("k", 0, 6), ("r", 0, 5), ("r", 0, 0), ("q", 0, 3),
            ("b", 1, 1), ("b", 1, 6), ("n", 1, 3), ("n", 1, 4),
            ("p", 1, 0), ("p", 2, 1), ("p", 2, 2), ("p", 3, 3),
            ("p", 3, 4), ("p", 1, 5), ("p", 2, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Est-Indienne & batterie centrale (Noirs)",
        "style": "king_fianchetto_battery",
        "pieces": [
            ("k", 0, 6), ("r", 0, 3), ("r", 0, 0), ("q", 2, 3),
            ("b", 1, 6), ("b", 2, 4), ("n", 2, 2), ("n", 1, 4),
            ("p", 2, 0), ("p", 1, 1), ("p", 3, 2), ("p", 1, 2),
            ("p", 3, 4), ("p", 1, 5), ("p", 2, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Forteresse Caro-Slav (Noirs)",
        "style": "central_fortress",
        "pieces": [
            ("k", 0, 6), ("r", 0, 5), ("r", 0, 1), ("q", 1, 4),
            ("b", 2, 1), ("b", 2, 2), ("n", 1, 3), ("n", 2, 5),
            ("p", 1, 0), ("p", 2, 0), ("p", 3, 2), ("p", 3, 3),
            ("p", 2, 4), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Batterie Dame-Fou sicilienne (Noirs)",
        "style": "queen_bishop_diagonal",
        "pieces": [
            ("k", 0, 6), ("r", 0, 4), ("r", 0, 0), ("q", 1, 2),
            ("b", 2, 1), ("b", 2, 4), ("n", 2, 2), ("n", 2, 5),
            ("p", 1, 0), ("p", 1, 1), ("p", 3, 3), ("p", 2, 3),
            ("p", 3, 4), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Roque long & batterie colonne e (Noirs)",
        "style": "queenside_doubled_rooks",
        "pieces": [
            ("k", 0, 1), ("r", 0, 4), ("r", 1, 4), ("q", 0, 3),
            ("b", 2, 2), ("b", 2, 3), ("n", 1, 3), ("n", 2, 5),
            ("p", 1, 0), ("p", 1, 1), ("p", 1, 2), ("p", 3, 3),
            ("p", 3, 5), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Fianchetto dame & centre Nimzo (Noirs)",
        "style": "queen_fianchetto_center",
        "pieces": [
            ("k", 0, 6), ("r", 0, 5), ("r", 0, 2), ("q", 1, 3),
            ("b", 1, 1), ("b", 2, 5), ("n", 2, 2), ("n", 2, 4),
            ("p", 1, 0), ("p", 2, 1), ("p", 3, 2), ("p", 3, 4),
            ("p", 1, 4), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Contre-attaque aile dame (Noirs)",
        "style": "flank_connected_rooks",
        "pieces": [
            ("k", 0, 6), ("r", 0, 4), ("r", 0, 3), ("q", 2, 1),
            ("b", 2, 4), ("b", 1, 6), ("n", 2, 2), ("n", 2, 5),
            ("p", 2, 0), ("p", 3, 1), ("p", 3, 2), ("p", 3, 3),
            ("p", 2, 3), ("p", 1, 5), ("p", 2, 6), ("p", 1, 7),
        ],
    },
    {
        "name": "Hérisson flexible (Noirs)",
        "style": "hedgehog_solid",
        "pieces": [
            ("k", 0, 6), ("r", 0, 5), ("r", 0, 0), ("q", 1, 3),
            ("b", 1, 1), ("b", 1, 2), ("n", 2, 4), ("n", 2, 5),
            ("p", 2, 0), ("p", 2, 1), ("p", 3, 2), ("p", 3, 3),
            ("p", 3, 4), ("p", 1, 5), ("p", 1, 6), ("p", 1, 7),
        ],
    },
]


def get_formations_for_color(color: str) -> List[dict]:
    """Return the list of 10 strategic formations for the requested color."""
    return WHITE_FORMATIONS if color == "white" else BLACK_FORMATIONS


def get_random_formation(color: str, rng: Optional[random.Random] = None) -> dict:
    """Pick one of the 10 strategic formations at random for the given color."""
    chooser = rng if rng is not None else random
    return chooser.choice(get_formations_for_color(color))


def apply_formation_to_board(
    board: List[List[str]], color: str, formation: dict
) -> List[List[str]]:
    """Place a formation's 16 pieces onto the given color's 4 home rows."""
    allowed_rows = range(4, 8) if color == "white" else range(0, 4)
    for r in allowed_rows:
        for c in range(8):
            board[r][c] = ""
    for piece, r, c in formation["pieces"]:
        board[r][c] = piece
    return board
