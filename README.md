# TejasBoard — standalone build

A local browser chess app backed by the TejasChess Stage 12 engine. It does not use Streamlit, custom components, npm, or remote JavaScript/CDN assets.

## Run (PowerShell)

From the folder containing `TejasBoard_Standalone`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\TejasBoard_Standalone\requirements.txt
.\.venv\Scripts\python.exe .\TejasBoard_Standalone\server.py
```

If your virtual environment is inside the TejasBoard_Standalone folder instead, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

Open http://127.0.0.1:8765. Stop with Ctrl+C.

## Personality

The UI exposes no personality controls. The server uses weight 50 and a 300cp candidate window, with candidate depth 3 and up to 40 candidates. This is the maximum configured influence used by this build; it is not proof that the model perfectly reproduces the player's style. The Stage 12 model is retained. The reranker now lets its learned preference score lead within the 300cp safety window; engine evaluation is a safety/tie-break signal rather than a dominant baseline bonus. Exact positions found in the 5,208-position personal move book use the most frequent legal move from your own games. The move book is built from your Stage 02 `move_decisions.csv` data.

## Notes

- All board interaction and chess legality are handled locally by Python `python-chess` and plain browser JavaScript.
- The frontend has no external JS imports. It is served directly by Python's standard-library HTTP server.
- The engine search runs locally. Default search depth is 4 and the engine call has a 10-second limit.


## Piece appearance

The board uses a warm brown-and-cream board palette and 12 locally bundled, fully opaque SVG piece illustrations. The bot replies automatically after your move; choosing Black also makes TejasChess play White first. No remote assets are loaded.

## Public deployment (Render)

This build is configured for Render and other platforms that provide a `PORT` environment variable. The server binds to `0.0.0.0`, and `/health` is available as a health-check endpoint. `render.yaml` contains a starter Blueprint configuration.

For a Render Web Service, use:

- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `python server.py`
- Health check path: `/health`

The server creates a separate server-side chess session for each browser using an HttpOnly, SameSite cookie. Game state is isolated between visitors. The engine/model is loaded once per server process, and engine searches are serialized because the search object is shared. Requests with oversized or malformed JSON bodies are rejected.

Before announcing a public launch, test the deployed service with multiple separate browsers/devices. This app currently has no accounts, persistent game storage, distributed session store, or multi-instance coordination. Keep it to a single server instance until those are added. A free instance may sleep when idle and may have limited CPU for engine searches.
