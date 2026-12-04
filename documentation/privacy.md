# Privacy and data ownership

Home Assistant Voice IO processes recordings on the machine where it runs. The library has no cloud recognition service and does not need an account.

## What stays local

- Training recordings
- Wake-phrase and negative examples
- Recent diagnostic trigger captures
- Optional response audio
- Your command configuration

The integration you attach may communicate with another system. Review that adapter separately; the core recognizer does not make an external action by itself.

The optional response generators are a deliberate exception to local-only processing. OmniVoice (`clone-response`) and Drama 3 Japanese (`drama-generate`, the Response generation Studio and `voice-io responses`) upload the selected reference recordings, their transcripts, the caption and the requested response text to the configured Hugging Face Space. Every path requires explicit upload consent: `--confirm-upload` on the command line, the consent box in Studio. This does not change the local recognition path.

Take checking stays local. It transcribes generated takes on your computer with faster-whisper; the only network access is the one-time download of the public Whisper model from Hugging Face. Takes, transcripts, reviews, ratings and notes stay in the private response workspace.

## Treat recordings as personal data

A voice recording can identify or reveal information about a person. Store the data folder privately, restrict access to the service user, and include recordings only in encrypted or otherwise protected backups.

Do not commit real household recordings, private response assets, automation tokens, entity IDs, or local hostnames to a public repository. Public tests should synthesize audio or use recordings with clear redistribution permission.

## Diagnostic retention

Wake-phrase mode stores a bounded queue of recent triggers for review. The current default keeps up to 20 trigger events. Dismiss unneeded events in the Studio, and periodically review the recordings folder as part of normal maintenance.

## Before sharing a bug report

Prefer logs, sanitized thresholds, and synthetic reproductions. If audio is essential, trim it to the minimum needed, remove unrelated speech, and share it only through a channel appropriate for personal data.
