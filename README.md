# AI Markets RunPod worker (`aimx-runpod-worker`)

Hướng dẫn huấn luyện riêng cho Denglish tutor, hotel-agent và model chấm phát
âm: [README_TRAINING.md](README_TRAINING.md).

GPU worker for **ai.aimarkets.vn**. One image, three runtimes:

| `AIMX_RUNTIME` | What it does |
|---|---|
| `serverless` (default) | RunPod Serverless handler (`handler.py`) |
| `pod` | Pulls jobs from the marketplace Redis queue (`pod_pull.py`) |
| `http` | Small HTTP API on `PORT` (`http_server.py`) |

The old Denglish tutor (Llama-3-70B LoRA, PhoWhisper, `voice_assistant.py`, `train.py`) is **not** in the image.

### Denglish tutor (separate from the AI Markets worker)

`data_preparation.py` builds the Denglish text tutor dataset from reviewed
examples; `train.py --project denglish` saves a LoRA adapter to
`outputs/denglish`. `voice_assistant.py` loads that adapter when present. It
uses OCR for text in uploaded images, multilingual speech recognition for
English/German practice, and TTS for spoken tutor replies. OCR/ASR text may
be used for reading, writing and grammar feedback, but cannot establish a
pronunciation score.

Pronunciation is delegated to `pronunciation_subagent.py` with the **original
audio**, reference sentence and language (`en`/`de`). Set
`DENGLISH_PRONUNCIATION_URL` to an HTTPS endpoint for a separately trained and
validated assessor; optionally set `DENGLISH_PRONUNCIATION_TOKEN`. Its response
must include a 0–100 `score`, `feedback` and `model`. Until such a model and
labeled learner-audio evaluation set exist, the tutor must say pronunciation
scoring is unavailable rather than fabricate a score. This client does not
enable the old tutor actions in `handler.py` or deploy them to production.

#### Train and publish the pronunciation assessor

Use real, consented learner recordings with a human pronunciation score from
0–100. Store them outside Git (the `pronunciation_data/` directory is ignored).
Create `labels.jsonl` beside your audio files, one JSON object per recording:

```json
{"audio":"audio/speaker01_001.wav","reference_text":"Where is the hotel?","language":"en","score":82,"score_source":"human","rater_id":"rater01","speaker_id":"speaker01","split":"train","consent_to_train":true}
```

Use WAV/FLAC, 0.5–20 seconds, 8–48 kHz, mono/stereo. Assign each speaker to
**one** split only. Provide at least 100 train and 20 eval recordings from at
least 3 train and 2 eval speakers, including at least 20/5 train/eval samples
for **each** language. Scores must come from people listening to
the original recording; the dataset does not use ASR similarity as a score.
German rows use `"language":"de"`. Label rights and consent must cover model
training; recordings are never included in the model upload.

```bash
pip install -r requirements.txt
python train_pronunciation.py --manifest /data/pronunciation/labels.jsonl --validate-only
python train_pronunciation.py --manifest /data/pronunciation/labels.jsonl
python predict_pronunciation.py --audio /data/pronunciation/test.wav --reference "Where is the hotel?" --language en
python upload_pronunciation_hf.py                     # review-only dry run
HF_TOKEN=... python upload_pronunciation_hf.py --confirm-upload
```

Training defaults to the [XLS-R 300M audio encoder](https://huggingface.co/facebook/wav2vec2-xls-r-300m)
and writes `outputs/pronunciation`. It keeps the best held-out-speaker MAE
checkpoint and refuses publication if it does not beat a train-mean baseline.
The uploader defaults to private `phgrouptechs/denglish-pronunciation` and
requires an explicit `--public` flag for a public repo. The model outputs an
overall score only; phoneme-level feedback and deployment of an HTTPS scoring
endpoint require separate evaluation and integration.

If you have no labeled recordings yet, the official
[Speechocean762 corpus](https://www.openslr.org/101/) provides English
learner speech scored by five human experts under **CC BY 4.0**. Download and
unpack it yourself, then run:

```bash
python prepare_speechocean762.py --source /data/speechocean762
python train_pronunciation.py --manifest pronunciation_data/speechocean762/labels.jsonl --languages en --validate-only
python train_pronunciation.py --manifest pronunciation_data/speechocean762/labels.jsonl --languages en
```

`prepare_speechocean762.py` copies the recordings into the Git-ignored
`pronunciation_data/` folder, preserves the official speaker split and maps
the expert `total` score from 0–10 to 0–100. The generated model card credits
the corpus. **This is an English bootstrap, not a validated model for
Vietnamese learners or German.** The source speakers are Mandarin-speaking;
collect and human-score consented Vietnamese learner recordings for local
calibration and separate German recordings before offering those scores in
the app. Do not use Common Voice transcripts as pronunciation scores.

---

## Tiếng Việt

### Mô hình (chỉ giấy phép dùng thương mại)

| Key | Hugging Face | Giấy phép | Việc | Mặc định | ~GB |
|---|---|---|---|---|---|
| `vieneu-tts` | `pnnbao-ump/VieNeu-TTS` (0.5B) | Apache-2.0 | TTS tiếng Việt + clone giọng | ✅ | 2 |
| `vieneu-tts-0.3b` | `pnnbao-ump/VieNeu-TTS-0.3B` | Apache-2.0 | TTS tiếng Việt nhanh (~2x) | ✅ | 1 |
| `neucodec` | `neuphonic/neucodec` | Apache-2.0 | codec của VieNeu (cần `HF_TOKEN`) | ✅ | 2 |
| `w2v-bert-2.0` | `facebook/w2v-bert-2.0` | MIT | encoder cho neucodec | ✅ | 3 |
| `chatterbox` | `ResembleAI/chatterbox` | MIT | TTS 23 ngôn ngữ khác (không có tiếng Việt) | ✅ | 14 |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | Apache-2.0 | ảnh | ✅ | 33 |
| `flux-schnell` | `black-forest-labs/FLUX.1-schnell` | Apache-2.0 | ảnh (gated, cần `HF_TOKEN`) | tuỳ chọn | 34 |
| `wan2.2-ti2v-5b` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache-2.0 | video (fast/talking/film) | ✅ | 34 |
| `cogvideox-2b` | `THUDM/CogVideoX-2b` | Apache-2.0 | video | tuỳ chọn | 14 |
| `birefnet` | `ZhengPeng7/BiRefNet` | MIT | tách nền | ✅ | 1 |
| `whisper-large-v3-turbo` | `openai/whisper-large-v3-turbo` | MIT | nhận dạng giọng nói | ✅ | 2 |
| `paddleocr-vl-1.5` | `PaddlePaddle/PaddleOCR-VL-1.5` | Apache-2.0 | OCR | ✅ | 2 |
| `vn-embedding` | `AITeamVN/Vietnamese_Embedding` | Apache-2.0 | embedding | ✅ | 3 |
| `vn-reranker` | `AITeamVN/Vietnamese_Reranker` | Apache-2.0 | rerank | ✅ | 3 |
| `ace-step-1.5` | `ACE-Step/Ace-Step1.5` | MIT | nhạc (sidecar, **chưa nối xong**) | ✅ | 11 |
| `qwen3.6-35b-a3b-awq` | `QuantTrio/Qwen3.6-35B-A3B-AWQ` | Apache-2.0 | LLM qua vLLM | ✅ | 26 |

Mặc định ≈137 GB, tất cả ≈185 GB → network volume **200 GB**. GPU mục tiêu: 1× 48 GB (A40 / RTX A6000).

**Định tuyến TTS:** `language: "vi"` (hoặc văn bản có dấu tiếng Việt) → VieNeu-TTS; ngôn ngữ khác → Chatterbox.
Chọn bản nhanh: `"model": "vieneu-0.3b"`. Giọng có sẵn: `Vinh, Binh, Tuyen, Doan, Ly, Ngoc`
(tên cũ như `ngoc-huyen`, `pham-tuyen` được map tự động). Clone giọng: gửi `ref_audio_url` (chỉ https công khai),
`ref_audio_base64` hoặc `ref_audio_path` + `ref_text` (nếu thiếu `ref_text` thì dùng Whisper để chép lại).

> **Lưu ý giấy phép VieNeu-TTS:** model VieNeu-TTS và VieNeu-TTS-0.3B phát hành theo **Apache-2.0**. Bộ dữ liệu
> huấn luyện `pnnbao-ump/VieNeu-TTS-1000h` là **CC-BY-NC-4.0**. Chủ dự án đã xem xét và chấp nhận dùng VieNeu
> dựa trên giấy phép Apache-2.0 của model (quyết định ngày 25/10/2026).

Bị chặn: `meta-llama/Meta-Llama-3-70B*`, `black-forest-labs/FLUX.1-dev` (phi thương mại), các tên `llama`, `denglish`, `lora`, `phowhisper`, `flux-dev`.

### Tải model lên volume

```bash
python prefetch_volume.py --list                 # bố cục, dung lượng, đã có / còn thiếu
python prefetch_volume.py                        # tải tất cả model mặc định (tiếp tục được nếu bị ngắt)
python prefetch_volume.py --models vieneu,vieneu-0.3b,neucodec,w2v-bert-2.0
python prefetch_volume.py --models all --json
```

`HF_TOKEN` chỉ cần cho repo gated (`flux-schnell`, `neucodec`; vào trang model trên huggingface.co bấm chấp nhận điều khoản trước). Token không bao giờ được in ra. Hoặc gửi job `{"action": "prefetch", "models": [...]}`.

### Redis (hàng đợi) và Postgres (lịch sử job)

* `REDIS_URL` (`redis://` hoặc `rediss://` cho TLS), `REDIS_KEY_PREFIX=aimarkets` – giống hệt `ai-marketplace-ai`
  (`aimarkets:aimx:q:paid|free`, `aimarkets:aimx:job:<id>`, `aimarkets:aimx:running`).
* `AIMX_DATABASE_URL` (hoặc `DATABASE_URL`), ví dụ `postgresql://aimx_worker:<mật khẩu>@<host>:5432/aimx_worker?sslmode=require`.
  Worker tự tạo bảng `aimx_jobs`, `aimx_volume_status` (`CREATE TABLE IF NOT EXISTS`). Postgres lỗi thì job vẫn chạy.
* Redis/Postgres trên VPS **không** mở ra internet; worker vào qua Tailscale (xem phần dưới).

### Triển khai RunPod Serverless (Deploy from GitHub)

RunPod build trực tiếp từ repo `hoang0650/denglish`, nhánh `master`, file `/Dockerfile`.
`handler.py` gọi `runpod.serverless.start({"handler": handler, ...})`; container chạy `scripts/entrypoint.sh`.

**Cài đặt endpoint (tạo trong RunPod console):**

| Mục | Giá trị |
|---|---|
| Source | GitHub → `hoang0650/denglish`, branch `master`, Dockerfile `Dockerfile`, build context `.` |
| GPU | 48 GB (A40 / RTX A6000 / L40S); 24 GB chỉ đủ cho TTS/STT/ảnh nhẹ |
| Container disk | 40 GB |
| Network volume | 200 GB, cùng data center với GPU đã chọn; serverless gắn ở `/runpod-volume` |
| Workers | Min 0, Max 1–2; Idle timeout 5–60 s; Execution timeout ≥ 900 s (video) |

**Biến môi trường (chỉ tên; giá trị đặt trong RunPod Secrets):**

| Biến | Bắt buộc | Ghi chú |
|---|---|---|
| `AIMX_RUNTIME` | có | `serverless` |
| `AIMX_VOLUME` | có | `/runpod-volume` |
| `HF_HOME` | có | `/runpod-volume/huggingface` |
| `HF_TOKEN` | cho repo gated | `flux-schnell`, `neucodec` |
| `TS_AUTHKEY` | để vào Postgres/Redis | auth key Tailscale **ephemeral + reusable** (nên gắn tag) |
| `AIMX_TAILNET_HOST` | không | mặc định `100.96.240.104` (123HOST) |
| `AIMX_TAILNET_PORTS` | không | mặc định `5432 6379` |
| `AIMX_TS_WAIT_SEC` | không | mặc định `90` |
| `AIMX_PG_DSN` (hoặc `AIMX_DATABASE_URL`) | để ghi lịch sử job | `postgresql://aimx_worker:<mật khẩu>@127.0.0.1:5432/aimx_worker` |
| `AIMX_REDIS_URL` (hoặc `REDIS_URL`) | chỉ khi `AIMX_RUNTIME=pod` | `redis://aimx-worker:<mật khẩu>@127.0.0.1:6379/0` |
| `REDIS_KEY_PREFIX` | không | `aimarkets` |

Khi có `TS_AUTHKEY`, entrypoint chạy `tailscaled` (userspace, state trong RAM), join tailnet với tên
`runpod-aimx-<RUNPOD_POD_ID>`, mở forward `127.0.0.1:5432` và `127.0.0.1:6379` tới `AIMX_TAILNET_HOST`
(qua `tailscale nc`), chờ Postgres/Redis trả lời rồi mới khởi động worker; `TS_AUTHKEY` bị xoá khỏi môi trường
của ứng dụng. Không có `TS_AUTHKEY` thì worker chạy thẳng với DSN bạn đưa vào. Tailnet lỗi thì worker vẫn chạy
(Postgres/Redis là tuỳ chọn với serverless) và ghi cảnh báo.

Trên 123HOST, Postgres/Redis chỉ nghe ở `100.96.240.104:5432/6379` (container `aimx-tsfwd-pg`, `aimx-tsfwd-redis`),
không mở ra IP công khai.

Chạy lệnh khác qua entrypoint (vẫn có tailnet): `bash /app/scripts/entrypoint.sh python prefetch_volume.py --list`.

#### Đổi auth key Tailscale (hết hạn sau tối đa 90 ngày)

Key chỉ nằm trong env (`TS_AUTHKEY`, hoặc `TAILSCALE_AUTHKEY`), không có trong code hay image. Trên RunPod,
endpoint `aimx-worker` (`veiasbyphk9rrd`) có env `TS_AUTHKEY={{ RUNPOD_SECRET_aimx_ts_authkey }}`. Key hết hạn chỉ
làm worker **mới** không vào được tailnet (worker đang chạy không bị ảnh hưởng). Khi đó log có
`ERROR: Tailscale auth key was rejected`, worker vẫn chạy nhưng không có Postgres/Redis, và job `health` trả về `"tailnet": "rejected"`.

1. Tailscale admin → Settings → Keys → **Generate auth key**: bật **Reusable**, **Ephemeral**, **Pre-approved**
   (gắn tag nếu ACL dùng tag), chọn thời hạn tối đa 90 ngày, rồi ghi lại ngày hết hạn.
2. Dokploy → app ai.aimarkets.vn (ai-marketplace-ai) → Environment: đặt `TAILSCALE_AUTHKEY=<key mới>`, **Deploy**.
   Khi khởi động, app chép key vào RunPod secret `aimx_ts_authkey`, và log ghi `[tailnet-key] WARNING: RunPod secret aimx_ts_authkey updated from TAILSCALE_AUTHKEY`.
   (Cách khác: RunPod console → Secrets → `aimx_ts_authkey` → Edit Secret Value.)
3. Worker mới boot sẽ dùng key mới. Để thay ngay các worker đang idle: RunPod → endpoint → Workers → Terminate idle,
   hoặc chờ chúng tự tắt.
4. Kiểm tra: gửi job `{"input": {"action": "health", "deep": true}}`. Kết quả đúng là `"tailnet": "ready"` và
   `checks.postgres.ok`, `checks.redis.ok` đều `true`.
5. Thu hồi key cũ trong Tailscale admin.

Node server `aimarkets-123host` không dùng auth key sau khi đã join. Hãy **Disable key expiry** cho máy này trong
Tailscale admin (Machines → aimarkets-123host → … → Disable key expiry); nếu không, node key của server tự hết hạn
và mọi worker mất kết nối dù auth key vẫn còn hạn.

### Chạy test

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt   # Windows: .venv\Scripts\pip
python -m pytest -q
# tuỳ chọn: AIMX_TEST_REDIS_URL=redis://127.0.0.1:6379/15 AIMX_TEST_DATABASE_URL=postgresql://... python -m pytest -q
```

---

## English

### Jobs

`action` (serverless `input.action`, HTTP path, or queue `kind`):

| action | HTTP | model |
|---|---|---|
| `tts`, `clone` | `/v1/tts` | VieNeu-TTS for Vietnamese, Chatterbox otherwise |
| `image` | `/v1/image` | Z-Image-Turbo (`"model": "flux"` for FLUX.1-schnell) |
| `fast`, `talking`, `film` | `/v1/video/fast`, `/v1/video/talking`, `/v1/film` | Wan2.2-TI2V-5B (`"model": "cogvideox"`) |
| `bg_remove` | `/v1/bg_remove`, `/v1/image/remove-bg` | BiRefNet |
| `stt` | `/v1/stt` | Whisper large-v3-turbo |
| `ocr` | `/v1/ocr` | PaddleOCR-VL-1.5 |
| `embed` / `rerank` | `/v1/embed`, `/v1/rerank` | AITeamVN embedding / reranker |
| `llm` | `/v1/llm` | Qwen3.6-35B-A3B-AWQ via the vLLM sidecar (`scripts/start_vllm.sh`) |
| `music` | `/v1/music` | ACE-Step 1.5 — **stub**: forwards to `AIMX_ACESTEP_URL` only |
| `train` | `/v1/train` | hand-off (ACT / Diffusion policy) |
| `prefetch`, `volume_status` | `/v1/prefetch` | volume management |

Tutor actions (`chat`, `agent_turn`, `generate_test`, `grade_test`) are rejected.
Media inputs accept `<name>_base64`, `<name>_url` (public https only; private, loopback, metadata hosts,
credentials in URLs and redirects to internal hosts are refused) or `<name>_path` (must be on the volume).

**VieNeu-TTS license note:** the VieNeu-TTS and VieNeu-TTS-0.3B model weights are **Apache-2.0**. The training
dataset `pnnbao-ump/VieNeu-TTS-1000h` is **CC-BY-NC-4.0**; the owner reviewed this and accepted shipping VieNeu
on the basis of the model's Apache-2.0 license (decision of 2026-10-25).

### Status

Implemented, unit-tested without a GPU (fake engines), **not yet run on a GPU**: tts (VieNeu + Chatterbox),
image, video, bg_remove, stt, ocr, embed, rerank, llm proxy. `music` is a stub until the ACE-Step API sidecar
is deployed. Prefetch was exercised for real against Hugging Face (VieNeu-TTS-0.3B, BiRefNet).

### Image

`Dockerfile` keeps `torch==2.8.0` / `torchaudio==2.8.0` / `torchvision==0.23.0` from the cu128 index and
installs everything else with `-c requirements.lock.txt` (the full pinned set for Python 3.12 + torch 2.8/cu128,
generated with `uv pip compile`; the command is in the file header). Every `requirements.*.txt` pins exact versions. `chatterbox-tts`, `vieneu` and `neucodec` are
installed with `--no-deps` because their own pins would replace torch; their runtime deps are listed in
`requirements.tts.txt`. Build a CPU-only puller image with `--build-arg AIMX_GPU_DEPS=0`.
vLLM pins a newer torch, so it runs from its own venv on the volume (see `scripts/start_vllm.sh`).
CI tags `<DOCKER_USERNAME>/aimx-runpod-worker:sha-<commit>` on pushes to master/main after the tests pass.

### Environment

See `.env.example` (names only). The important ones:

* `AIMX_RUNTIME`, `AIMX_VOLUME`, `HF_HOME`, `HF_TOKEN` (gated repos only)
* `AIMX_REDIS_URL` / `REDIS_URL`, `REDIS_KEY_PREFIX=aimarkets`, `REDIS_TLS_CA_FILE`
* `AIMX_DATABASE_URL` / `AIMX_PG_DSN` / `DATABASE_URL`, `AIMX_DB_SSLMODE`
* `TS_AUTHKEY`, `AIMX_TAILNET_HOST`, `AIMX_TAILNET_PORTS`, `AIMX_TS_WAIT_SEC` (Tailscale, see below)
* `AIMX_HTTP_TOKEN` (HTTP mode bearer token), `AIMX_VLLM_*`, `AIMX_ACESTEP_URL`
* `AIMX_VIENEU_DEFAULT` (`vieneu-tts` or `vieneu-tts-0.3b`), `AIMX_VIENEU_VOICE`, `AIMX_TTS_DEFAULT_LANG`

### Deploying on RunPod Serverless (Deploy from GitHub)

RunPod builds `hoang0650/denglish`, branch `master`, `/Dockerfile`. `handler.py` calls
`runpod.serverless.start({"handler": handler, ...})`; the container runs `scripts/entrypoint.sh`.

**Endpoint settings (create in the RunPod console):**

| Setting | Value |
|---|---|
| Source | GitHub → `hoang0650/denglish`, branch `master`, Dockerfile `Dockerfile`, build context `.` |
| GPU | 48 GB (A40 / RTX A6000 / L40S); 24 GB only fits TTS/STT/light image jobs |
| Container disk | 40 GB |
| Network volume | 200 GB in the same data center as the GPU; serverless mounts it at `/runpod-volume` |
| Workers | min 0, max 1–2; idle timeout 5–60 s; execution timeout ≥ 900 s (video) |

**Environment variables (names only; put values in RunPod secrets):**

| Variable | Required | Notes |
|---|---|---|
| `AIMX_RUNTIME` | yes | `serverless` |
| `AIMX_VOLUME` | yes | `/runpod-volume` |
| `HF_HOME` | yes | `/runpod-volume/huggingface` |
| `HF_TOKEN` | gated repos | `flux-schnell`, `neucodec` |
| `TS_AUTHKEY` | to reach Postgres/Redis | Tailscale auth key, **ephemeral + reusable** (tag it) |
| `AIMX_TAILNET_HOST` | no | default `100.96.240.104` (123HOST) |
| `AIMX_TAILNET_PORTS` | no | default `5432 6379`; `15432:5432` = local 15432 → remote 5432 |
| `AIMX_TS_WAIT_SEC` | no | default `90` |
| `AIMX_PG_DSN` (or `AIMX_DATABASE_URL`) | job log | `postgresql://aimx_worker:<password>@127.0.0.1:5432/aimx_worker` |
| `AIMX_REDIS_URL` (or `REDIS_URL`) | only for `AIMX_RUNTIME=pod` | `redis://aimx-worker:<password>@127.0.0.1:6379/0` |
| `REDIS_KEY_PREFIX` | no | `aimarkets` |

### Connecting from RunPod to Redis / Postgres on the VPS (Tailscale)

RunPod workers have changing IPs, so nothing is published to the internet. With `TS_AUTHKEY` set, the
entrypoint:

1. starts `tailscaled --tun=userspace-networking --state=mem:` (no `/dev/net/tun`, no state on disk),
2. joins the tailnet as `runpod-aimx-<RUNPOD_POD_ID>` with `--accept-dns=false` (key passed via a 0600 file),
3. opens `socat` forwards `127.0.0.1:5432` and `127.0.0.1:6379` → `AIMX_TAILNET_HOST` through `tailscale nc`,
4. waits until Postgres answers an SSLRequest and Redis answers `PING` (`scripts/tailnet_wait.py`),
5. drops `TS_AUTHKEY`/`TAILSCALE_AUTHKEY` from the environment, exports `AIMX_TAILNET_STATUS` (shown as `tailnet` in
   the health job) and starts the worker.

Without `TS_AUTHKEY` the worker starts directly with whatever DSN you give it. If the tailnet does not come up
within `AIMX_TS_WAIT_SEC` the worker still starts (Postgres and Redis are optional for serverless jobs) and logs
a warning. To run another command with the same tailnet setup:
`bash /app/scripts/entrypoint.sh python prefetch_volume.py --list`.

On 123HOST, Postgres and Redis listen only on the tailnet IP `100.96.240.104` (containers `aimx-tsfwd-pg`,
`aimx-tsfwd-redis`, `alpine/socat` on `dokploy-network`); the public IP has no 5432/6379. Credentials are
least-privilege: Postgres role `aimx_worker` owns only database `aimx_worker`; Redis ACL user `aimx-worker` may
only touch `~aimarkets:aimx:*` with `get set zrevrange zrem sadd srem smembers ping`.

#### Rotating the Tailscale auth key (expires after at most 90 days)

The key lives only in env (`TS_AUTHKEY`, or the alias `TAILSCALE_AUTHKEY`), never in code or the image. On RunPod,
endpoint `aimx-worker` (`veiasbyphk9rrd`) has `TS_AUTHKEY={{ RUNPOD_SECRET_aimx_ts_authkey }}`. An expired key only
stops **new** workers from joining; running workers keep their connection. A rejected key logs
`ERROR: Tailscale auth key was rejected`, the worker still starts without Postgres/Redis, and the `health` job reports
`"tailnet": "rejected"`. A missing key while a DSN points at 127.0.0.1 reports `"tailnet": "missing"`.

1. Tailscale admin → Settings → Keys → **Generate auth key**: **Reusable**, **Ephemeral**, **Pre-approved**
   (plus tags if your ACLs use them), expiry up to 90 days; note the expiry date.
2. Dokploy → the ai.aimarkets.vn app (ai-marketplace-ai) → Environment: set `TAILSCALE_AUTHKEY=<new key>` and **Deploy**.
   On startup it copies the key into the RunPod secret `aimx_ts_authkey` and logs
   `[tailnet-key] WARNING: RunPod secret aimx_ts_authkey updated from TAILSCALE_AUTHKEY`. (Or: RunPod console → Secrets → `aimx_ts_authkey` → Edit Secret Value.)
3. Workers use the new key on their next boot; terminate idle workers in the endpoint's Workers tab to roll at once.
4. Check with a job `{"input": {"action": "health", "deep": true}}`: expect `"tailnet": "ready"` and
   `checks.postgres.ok` / `checks.redis.ok` true.
5. Revoke the old key in the Tailscale admin.

The server node `aimarkets-123host` does not use an auth key once joined. **Disable key expiry** for it in the
Tailscale admin (Machines → aimarkets-123host → … → Disable key expiry); otherwise its node key expires on its own
and every worker loses Postgres/Redis even with a valid auth key.

The marketplace must add the new kinds (`bg_remove`, `stt`, `ocr`, `embed`, `rerank`, `music`, `llm`) to
`providers/aimx_models.py` before enqueuing them for pod mode; serverless/HTTP accept them now.
Job outputs never touch the network volume, which holds model weights and caches only. Each output file is
written to local scratch (`AIMX_SCRATCH_DIR`, default `/tmp/aimx-jobs`; paths under the volume are refused),
stored in Postgres `aimx_job_artifacts` (bytea, up to `AIMX_DB_ARTIFACT_MAX_BYTES`, 100 MB) and in Redis
`{prefix}:aimx:artifact:{id}` (base64, 7 days, when Redis is configured and the blob fits `REDIS_MAX_VALUE_BYTES`),
then deleted. The result carries `artifact_url` = `aimx-artifact://<id>` plus `artifact_id`, `artifact_mime`,
`artifact_bytes`, `artifact_sha256`, `artifact_store`; serverless responses also inline `artifact_base64` up to
`AIMX_INLINE_ARTIFACT_MAX_BYTES` (8 MB). Downloaded/decoded inputs also live in scratch and are deleted after the job.
If no store accepts an output, the job fails instead of keeping the file.
