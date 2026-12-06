# FireRedASR2S (vendored)

This directory contains only the `fireredasr2` inference package from:

- Source: https://github.com/FireRedTeam/FireRedASR2S
- License: Apache License 2.0 (see `LICENSE`)
- Purpose: FireRedASR2-AED inference in `run_transcription_v2.py`

Model weights are **not** included. Download them separately:

```bash
modelscope download \
  --model xukaituo/FireRedASR2-AED \
  --local_dir ~/.cache/modelscope/models/FireRedASR2-AED
```

Set `FIRERED_MODEL_DIR` to override the default path.
