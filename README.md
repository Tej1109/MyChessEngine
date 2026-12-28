# TejasBoard — standalone search-only build

A local browser chess app backed by the TejasChess search engine. It does not use Streamlit, custom components, npm, or remote JavaScript/CDN assets.

## Run (PowerShell)

From the folder containing `TejasBoard_Standalone`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\TejasBoard_Standalone\requirements.txt
.\.venv\Scripts\python.exe .\TejasBoard_Standalone\server.py
```

If your virtual environment is inside the `TejasBoard_Standalone` folder instead, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

Open http://127.0.0.1:8765. Stop with Ctrl+C.

## Decision architecture

- The web server calls `TejasChess.choose_move()` directly.
- No personal move book is loaded or consulted.
- No pairwise preference model is loaded or consulted.
- No historical move can override the search result.
- The current evaluator is the existing hand-designed positional evaluator. It is not yet the learned DNA-weighted evaluator; that is the next research/development stage.
- The transposition table is cleared at the start of each root search because repetition and move-count draw rules depend on game history, which is not fully represented by the position hash.

## Notes

- Board interaction and chess legality are handled by Python `python-chess` and plain browser JavaScript.
- The frontend has no external JS imports. It is served directly by Python's standard-library HTTP server.
- Default search depth is 4 and the engine call has a 10-second limit.

## Public deployment (Render)

The server binds to `0.0.0.0`; `/health` is available as a health-check endpoint. `render.yaml` contains a starter Blueprint configuration.

For a Render Web Service, use:

- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `python server.py`
- Health check path: `/health`

The server creates a separate server-side chess session for each browser using an HttpOnly, SameSite cookie. Game state is isolated between visitors. Engine searches are serialized because the search object is shared. Requests with oversized or malformed JSON bodies are rejected.

Before public launch, test multiple browsers/devices. The app has no accounts, persistent game storage, distributed session store, or multi-instance coordination. Keep it to a single server instance until those are added.
