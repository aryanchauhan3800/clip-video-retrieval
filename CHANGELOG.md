# Changelog

## Stage 1

- Built timestamp-based MP4 sampling, a persistent CLIP index, search and a contact sheet.
- Added per-video event intervals after the action-only search failed the reversed Q05 check. Kept both baselines accessible by CLI flag.
- Compared 1, 2 and 4 fps on 20 development questions. Added a replay check, Q05 timeline, timing reports and offline tests.
- Separated the brief notes, setup commands and evaluation protocol. The contact sheet now defaults to `contact_sheet.png`. Refreshed the action-only timing log using the current CLI. Retrieval and saved answers are unchanged.
