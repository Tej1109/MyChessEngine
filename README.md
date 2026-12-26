<<<<<<< HEAD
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
=======
# MyChessEngine
MyChessEngine
>>>>>>> fca1ec5f5eb2d778390b645344f4efdceff0d8da
