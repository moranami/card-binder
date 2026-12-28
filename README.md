# Card binder

A trading card collection app for kids. Each kid gets a binder, looks up cards by name or number, and sees what they are worth.

- Plain static files, no build step. GitHub Pages serves the root of `main`.
- Binders are saved in the browser on each device. Use "For grown-ups" on the home screen to back up or move them.
- Card data and prices come from [TCGdex](https://tcgdex.dev), which needs no API key. Prices are TCGplayer (US dollars), or Cardmarket (euros) when there is no US price.
- "Add from a photo" finds several cards in one picture (`scan.js`) by comparing them with the fingerprints in `scan-index.bin`. It runs on the device, so photos are never uploaded. Rebuild the index with `tools/build-index.py` when new sets come out.
- `sw.js` keeps the app itself opening offline.

A home project, not made or endorsed by Nintendo or The Pokémon Company.
