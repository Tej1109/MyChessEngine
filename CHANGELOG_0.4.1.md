# TejasChess / TejasBoard 0.4.1

## Backend cleanup and correctness
- Removed stale `style_model` and `model_load_error` fields from the `/api/state` payload; the search-only `TejasChess` class does not expose those attributes.
- Removed the legacy personalized engine class, feature extraction, and pairwise preference-model imports from the engine module.
- Removed the legacy personality UCI options and made the command-line/UCI entry points instantiate `TejasChess` directly.
- Reduced runtime Python dependencies to `python-chess`; no joblib, pandas, NumPy, or serialized preference model is required.
- Clear the transposition table at the start of each root search so scores are not carried between games/positions with different repetition histories.
- After an engine search, validate both the FEN and complete move stack before committing the move. FEN alone omits move history and can match after an undo/reset.
- Kept `static/index.html` and all frontend assets byte-for-byte unchanged.

## Undo
- Kept turn-aware undo: after a completed human/bot pair, undo both plies; when the bot has not replied yet, undo only the human's pending move; when playing Black, undoing the bot's opening removes only that opening move.

## Scope
- This is still a search-only baseline with the existing hand-designed positional evaluator. Learned chess-DNA weights have not yet been fitted or integrated.
