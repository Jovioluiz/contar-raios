# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A lightning counter for video, aimed at dashcams with rolling shutters. `contar_raios.py` is the whole detector: one file, run from the command line. `analisar_videos.ipynb` is a batch driver that runs the script on every video in `videos/` and shows the results. There is no git repo, test suite, linter or packaging.

## Commands

Python is reached through `py` (Python 3.13). `python` is not on PATH on this machine. Dependencies: `opencv-python numpy matplotlib`, plus `pandas` for the notebook.

```sh
# Analyse one video; writes <prefix>.csv/.json/.png/_quadros.jpg
py contar_raios.py videos/video_exemplo.mp4 --saida videos/resultados/video_exemplo.mp4

# Choose the montage frames and crop by hand (rows:rows,cols:cols in original pixels)
py contar_raios.py video.mp4 --quadros 168,172,179 --recorte 60:1000,560:2230

py contar_raios.py -h   # every tuning flag (--limiar, --limiar-canal, --gap-raio-s, ...)
```

**Evaluation:** `py avaliar.py` runs the detector on every video listed in `anotacoes.csv` and compares it with the hand marks. The user marks **every flicker** (each return stroke, one mark per lighting-up), not only flash starts. An empty time means "checked, no lightning". The comparison runs at two levels:
- **Piscadas (flickers):** marks are matched one-to-one with the detector's pulses (its per-pulse `.csv`), nearest pair first, within `--tolerancia-pulso` (0.1 s). Marks and pulses mostly agree within 0-20 ms.
- **Relampagos (flashes):** marks are grouped into flashes with the detector's own NLDN rule (`--gap-raio-s`/`--max-duracao-s`; keep them equal to the detector's), then compared with events by interval overlap (`--tolerancia` 0.5 s). The report counts merged ("fundido") and split ("dividido") flashes.

Results go to `videos/avaliacao/`: `avaliacao.csv` (per flicker: mark, matched pulse, difference in ms) and `avaliacao_relampagos.csv` (per flash). `--reaproveitar` reuses existing JSON/CSV outputs; detector flags go after `--` (e.g. `py avaliar.py -- --limiar 10`). Use this to judge any detector change.

**Annotating:** `py marcar.py [videos...]` is an OpenCV frame-stepping player. With no arguments it opens every video in `videos/` not yet in `anotacoes.csv`. It shows frame number and time to the millisecond (time = frame / fps, the same convention as the detector). Keys `1`/`2`/`3` mark a flicker as `canal` (channel visible), `clarao` (flash only) or `duvida` (unsure); `m` repeats the last type, `t` cycles the nearest mark's type, `x` deletes the nearest mark, `n` marks the video as checked with no lightning. `anotacoes.csv` has the columns `video,tempo_s,tipo`; `tipo` may be empty (old files load as "sem tipo"). In `avaliar.py`, `duvida` marks are neutral: they are never "missed", and an event matching only `duvida` marks is neither a hit nor a false positive. Recall is also reported per mark type. Each change rewrites only that video's rows in `anotacoes.csv`, atomically. A video closed with no marks and no `n` stays out of the file, i.e. "not checked". Keep that distinction: a row with an empty time means "checked, no lightning".

`videos/video_exemplo.mp4` is the quickest check: its committed result is 1 sequence with a channel, 3 distinct channels and 37 pulses (`videos/resultados/video_exemplo.mp4.json`). After changing the detector, compare new outputs against the files in `videos/resultados/`.

Batch run: the notebook calls the script as a subprocess for each video, with `PYTHONUTF8=1`. It names output prefixes `resultados/<video name with extension>`, skips any video whose `.json` already exists unless `REFAZER = True`, and writes `resultados/resumo.csv` (utf-8-sig). The paths in the notebook are hardcoded absolute paths.

## Detector pipeline (`main`)

Two signals are gathered in **one pass** over the video (`ler_perfis`):

0. **Repeated frames.** Many videos were converted to a higher fps by copying frames (2-8 copies each). `ler_perfis` drops any frame whose 192x108 thumbnail differs from the previous one by less than `LIMIAR_REPETIDO` on average, and returns the original numbers of the kept frames (`numeros`). Everything in the band pipeline works on kept-frame indices; `tempos_dos_quadros` gives each kept frame its start time and readout period (the typical gap between kept frames, so a frozen stretch does not stretch one frame's readout). Pulses and events store original frame numbers. Without this, each copy restarted the rolling-shutter readout and became a new pulse. `validar_forma` still reads repeated frames (see PENDENCIAS.md).
1. **Brightness bands (timing).** Each frame is shrunk to `--altura` (432) rows, cropped to the top `--corte-inferior` (86%, which cuts off the dashboard and timestamp), and reduced to a per-row median, both for the whole width and for `SETORES` = 6 column sectors. `residuo_temporal` subtracts the median of the same row over ±`--raio-temporal` frames. `faixas` finds runs of bright rows that also rise across the width (`cobre_a_largura`). That means ≥5 of the 6 sectors, or a localized flash: ≥`MIN_SETORES_LOCAL` (3) adjacent sectors whose light appeared abruptly (those sectors were dark in the previous frame, or the previous frame already had a band). Distant flashes at dusk often light only half the sky. The rolling shutter means a band's row position gives sub-frame timing: `agrupar` turns `(frame + row/altura) / fps` into seconds (`altura` is the full analysis height, not the cropped one), merges bands into **pulses** (gap ≤ `--gap-pulso-ms`) and pulses into **events**. Bands join the current pulse in three cases: the gap is small; `continua_no_proximo` applies (a band near the bottom of the crop continues at the top of the next frame, and only the visible dark rows count as the gap); or `apagando` applies (the next frame's band starts at the top and is no brighter, so it is decaying light, not a new stroke). Events follow an NLDN-style flash rule: a pulse joins if it starts ≤ `--gap-raio-s` (0.5) after the previous pulse **and** ≤ `--max-duracao-s` (2.0) after the event's first pulse. Without that cap, active storms chained into 5–6 s "events". The 2.0 s cap was chosen from the user's hand counts: `15839361` has 3–4 flashes and `11025478` has 3–5 flashes between 57 and 63 s. Caps of 1.0 and 1.5 s over-split `15839361`.
2. **Thin channel lines (shape).** At the same time, `BuscadorDeLinhas` checks each frame, resized to `ALTURA_FORMA` = 648 rows, for new thin, long, sinuous lines brighter than the sky. It uses a top-hat filter, excludes the bottom 18% (the road), and subtracts the "scenery" made of thin structures from recent frames. This catches channels that barely brighten the image.

Next, `classificar_por_forma`:
- adds line-only events (`so_linha`) that are not within 1 s of a brightness event,
- groups events less than 2 s apart into **sequences**,
- re-reads only the frames it needs (`ler_cinzas`) and runs `validar_forma` once per sequence. That function accumulates thin lines over the sequence plus 2 extra half-second windows: a static channel piles up, moving objects do not. Each connected part of the accumulated map becomes a candidate channel. A candidate must pass the shape thresholds (the `MIN_*`/`MAX_*` constants at the top of the file), must not persist ~1 s afterwards, and must show lit vs. unlit contrast (`MIN_CONTRASTE`, `MAX_CONTRASTE_APAGADO`).
- The "before" window (scenery) and the "after" window (persistence) each take up to `janela` frames that belong to **no other event**, searched up to `BUSCA_JANELAS` windows away. "Other event" means from `janela//2` before its first pulse to `2*janela` after its last pulse. Lightning often strikes the same spot again within seconds; without this exclusion, the repeat strike made a real channel look like fixed scenery. "Persists" requires the structure in most of the after-frames, so a slowly fading channel is not mistaken for scenery.
- Channel boxes are scaled back to original resolution. Each channel is assigned to the event in its sequence where it appears most often, with ±`janela//2` tolerance. A saturated flash hides the channel until the sky dims, so the channel often shows up just after the event's last pulse.

Final classes: `raio_com_canal`, `clarao_sem_canal` (strong: intensity ≥ `--confirmar-em` or ≥3 pulses), `possivel`. Line-only events without a confirmed channel are dropped.

Outputs: the CSV has one row per pulse. The JSON holds the summary counts plus `detalhe` (events with their channels); the notebook reads `detalhe`, `classe`, `canais` and the top-level count keys, so keep those keys in sync if you rename them. The PNG is a two-panel plot. `_quadros.jpg` is a frame montage with the channel boxes drawn in yellow.

## Repo layout notes

- `PENDENCIAS.md` is the to-do list and the state of ongoing investigations. Read it before starting detector work.
- `experimentos/` holds diagnostic and experiment scripts (not part of the pipeline). `banco.py` caches each annotated video's profiles in `experimentos/cache_perfis/` and recomputes only bands and grouping, giving pulse-level precision/recall in seconds. Use it to try band and grouping rules before a full `avaliar.py` run.
- Videos are not committed (`.gitignore`); they exist only on the user's machine.
- Memory is tight on this machine. A full `avaliar.py` run was killed while working on `11025478`. Run heavy jobs one video at a time and do not restart killed jobs without asking.

## Conventions

- Identifiers, comments, CLI help and console messages are in Portuguese **without accents** (ASCII). User-facing plot labels (`ROTULOS`, chart titles) use proper accents and decimal commas.
- Errors are reported with `raise SystemExit("...")`, not exceptions.
- Tuning constants sit at module level (shape validation) or are CLI flags (band detection). Shape thresholds are measured at `ALTURA_FORMA`, so they are independent of the video's resolution.
