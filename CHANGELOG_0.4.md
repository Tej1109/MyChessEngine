# TejasChess / TejasBoard 0.4

## Decision architecture changes
- Removed personal move-book overrides from the web server's move-selection path.
- Removed pairwise style-model reranking from the web server's move-selection path.
- The server now asks the search engine directly for its move.
- Removed runtime dependency on the serialized pairwise preference model and historical move book.
- Made undo turn-aware so a black-side human can undo the bot's opening move without popping an unrelated ply; normal human/bot reply pairs are undone together.

## Important scope note
This is a clean search-only runtime baseline. The existing static positional evaluator remains in place. It is **not yet** a learned DNA-weighted evaluator. The next development step is to derive interpretable positional DNA features and fit/calibrate their weights from the chess dataset, then integrate those weights into evaluation (not move selection).
