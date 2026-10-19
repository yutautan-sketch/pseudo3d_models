# S5-18 section 15: records held outside git (rewritten 2026-10-05 after the management check)

Why this file exists: from the 15.2.4 (c) check until the adopted arm A AND arm B have both FINISHED,
no tracked file (report included) may change. Everything below is transcribed into the report after B ends.
Report text for the management chat: .tmp/s5_18_report_15_3_draft.md (draft 2).

## Revisions
- first launch (interrupted): d9b339ed5d49732ae551401b1e7e4bcfb978a447 -- pre-launch (0): git status 0 lines,
  free 4758750400512 B, GPU 344 / 32607 MiB (already in report 15.2.1)
- fixed revision for the adopted A and for B: c590c7688d9ce3720d0a9af6fb0333aebd144551 (head16 c590c7688d9ce372),
  docs-only on top of d9b339e; Stage5/ code diff vs d9b339e: none. Fixed from 15.2.4 (c) until B finishes.

## Attempts (arm A, EX_DATE=261005)

| attempt | launched at | where | state | used as result |
| --- | --- | --- | --- | --- |
| train_a_261005_20261005T150943 | 15:09:43 | tmux default / train_01 | interrupted (KeyboardInterrupt) after run_provenance.json (rev d9b339e); updates done unknown, 0..79; no epoch record, no checkpoint; run dir moved to <run>.interrupted_20261005T150943 (8 files) | no |
| train_a_261005_20261005T151027 | 15:10:27 | tmux default / train_02 | refused by the launcher (output dir not empty), exit 1, before manifest and teacher read | no |
| train_a_261005_20261005T154526 | 15:45:26 | tmux -L train_03 / s5_18_a_restart | completed, exit 0, end 20:21:41 (16575 s); completed_normally true | **yes (adopted arm A)** |

Teacher-input reads for training so far: 2 (the interrupted attempt and the adopted one).

## Restart checks (15.2.4)
- (a) no process; tmux default socket only (mem_obs: watch; test_01, train_01, train_02: idle bash); no
  resurrect/continuum in the tmux config; cron 0; synchronize-panes off everywhere. User: the first launch (and all
  S5-18 work) in train_01, the 15:10:27 launch in train_02. Route of the 15:10:27 launch: UNIDENTIFIED. User's view:
  SSH sync after the hardware problem [inference, not verifiable from the PC]. Completing without a double launch in
  an independent tmux server is a fact; it does not show the cause is gone.
- (b) moved aside with mv -n: source cleared, destination present, 8 files; attempt dirs (2) and the manifest (1) kept.
- (c) git status 0 lines; HEAD c590c76... (above); free 4758749560832 B; GPU 346 / 32607 MiB; no process.
- (d) tmux -L train_03 -f /dev/null, session s5_18_a_restart (by convention the SESSION should have been named
  train_03; correction deferred by the user; record the names as used). Inside: socket /tmp/tmux-1000/train_03 and
  session confirmed (TMUX agrees), train_03 has this session only, default server unchanged, controlled variables 0,
  conda dualtrack311 active (harmless: fixed PYTHON path, env -i). After launch (read-only check from train_01):
  run_provenance git head16 c590c7688d9ce372, dirty False.

## Adopted arm A result
- extraction (15.1.4 (2)) JSON: .tmp/s5_18_arm_a_extraction_20261005.json
  (copied from .tmp/log.txt; log.txt is a scratch file and may be overwritten)
- summary, per-epoch table and the reference observation: draft 15.3.2

## Pending
- management re-audit of draft 2 and the arm B approval
- arm B: launch per draft 15.3.3; full-hash check against A right after B's run_provenance.json appears;
  extraction with the B additions after it ends
- after B ends: transcribe this file and the draft (with the management replies) into the report; then the user commits

## arm B approval (management, 2026-10-05; relayed by the user, not yet in the report)
- accepted: adopted arm A completed; draft 2 points reflected
- approved once: arm B, 20 epochs under 15.3.3; one teacher-input read; 1,580 updates / 12,600 microbatches if normal
- before launch: clean, same revision, no leftover process, GPU, output dir absent
- completion: completed_normally AND normalizer group counts (exact + within = 79 per epoch) AND the relative difference
- abnormal stop: stop and report, no automatic re-run; parity / official evaluation / T-plan / geometry / comparison: separate approval

## arm B completed and transcription done (2026-10-06)
- attempt train_b_261005_20261006T035349 (train_03 / s5_18_b), exit 0, 03:53:49-08:30:05 (16576 s); completed_normally true;
  normalizer exact 79 / within 0 every epoch, rel diff max 0.0; aux best epoch 10
- extraction JSON: .tmp/s5_18_arm_b_extraction_20261006.json
- still missing from the user: 15.3.3 step 4 output (full-hash A/B comparison); step 1/2 outputs for B
- transcribed into the report as 15.3 (draft 2 unchanged except the "record location" sentence), 15.4 (management
  replies, summarised), 15.5 (B result), 15.6 (requests). Revision fixing ended when B finished.
- step 4: full_head_equal_to_a True, both dirty False; step 1 shared (free before B 4758544752640); step 2 not shared. Report v44.
