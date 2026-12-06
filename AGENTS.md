# Public repository guidance

- This repository is **public** on GitHub (`home-assistant-voice-io`). Anything
  committed here is published. Household-specific material belongs in the
  separate private deployment repository, never here.
- This is a code repository; keep it clean. Never add logs, run output,
  generated reports (HTML or otherwise), experiment logs, trial results, review
  notes, or session write-ups, whether or not they are private. The only
  generated HTML here is the documentation site in `docs/`, built from
  `documentation/`.
- Never add draft or final response lines, transcripts, voice captions, or
  reference-voice details. Code, tests and documentation use generic examples
  only.
- Before committing, check the remote with `git remote get-url origin` so a
  change meant for the private repository does not land here.
- Keep this repository automation-neutral and cross-platform. Platform service
  integrations must be optional and guarded by runtime capability checks.
- Never add household recordings, spoken response assets, webhook IDs, entity
  IDs, private hostnames, credentials, or device-specific gain settings.
- Tests must synthesize audio or use explicitly redistributable fixtures.
- Preserve the `ha_voice` import namespace and public action/config contracts
  across compatible releases; document intentional breaking changes.
- Run the test suite and build both distributions before publishing a release.
