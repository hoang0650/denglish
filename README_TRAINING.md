# Huấn luyện các model Denglish và PHHotel

**Đang chạy trên RunPod?** Xem ngay [cách kiểm tra, tiếp tục và tải checkpoint](#tiếp-tục-phiên-denglish-viesi-trên-runpod).

Tài liệu này hướng dẫn các pipeline riêng trong repo `denglish`. Chạy lệnh từ
thư mục gốc của repo trên máy có CUDA GPU (ví dụ RunPod). Các lệnh upload mặc
định chỉ kiểm tra; không tự đăng model khi train xong.

| Model | Việc được học | Script dữ liệu | Script train | Đích Hugging Face |
| --- | --- | --- | --- | --- |
| Gia sư tiếng Đức VIESI mới | Văn bản tiếng Đức và giải thích tiếng Việt từ dữ liệu đã duyệt; train từ đầu | `data_preparation.py --viesi-german` | `train_viesi.py` (pretrain rồi SFT) | Chưa phát hành; checkpoint cục bộ |
| Denglish Llama cũ | Adapter sửa bài Anh/Đức hiện hành | `data_preparation.py` | `train.py --project denglish --legacy-llama` | `phgrouptechs/Denglish-8B-Instruct` |
| Hotel agent | Tư vấn Fanpage/Zalo OA/Telegram; học dùng kết quả tool, văn bản OCR và bản chép lời đã duyệt; trả lời có thể đưa qua TTS | `data_preparation1.py` | `train.py --project hotel-agent` | `phgrouptechs/hotel-agent` |
| Pronunciation assessor | Chấm điểm tổng thể từ **âm thanh gốc + câu mẫu** | `pronunciation_data.py` / `prepare_speechocean762.py` | `train_pronunciation.py` | `phgrouptechs/denglish-pronunciation` |

## 1. Chuẩn bị môi trường

1. Dùng Python 3.10+ trong virtual environment trên máy Linux có GPU. Cài bản
   PyTorch và torchaudio tương thích driver/CUDA theo
   [hướng dẫn chính thức của PyTorch](https://pytorch.org/get-started/locally/).
2. Với **pipeline LoRA cũ và hotel-agent**, cài phụ thuộc train và kiểm tra GPU:

   ```bash
   python -m pip install -r requirements.training.txt
   python -c "import datasets, transformers, peft, trl, bitsandbytes, accelerate; print('training dependencies OK')"
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
   ```

   `requirements.txt` gồm cả `faster-whisper`, TTS và các thư viện cho luồng
   nghe/nói. Không cần cài các gói đó để chạy `data_preparation.py`,
   `data_preparation1.py` và `train.py`. Trên pod mới, PyAV (`av`) có thể bị
   build từ source và dừng ở lỗi `pkg-config is required for building PyAV`;
   khi đó `pip install -r requirements.txt` chưa hoàn tất, nên bước chuẩn bị
   dữ liệu tiếp theo báo `No module named 'datasets'`. Chạy lệnh cài
   `requirements.training.txt` ở trên để tiếp tục train. Nếu cần cài riêng
   luồng giọng nói sau này, kiểm tra `python --version` và dùng môi trường có
   wheel PyAV tương thích; khi phải build từ source, cài `pkg-config` cùng
   thư viện FFmpeg development trước khi cài gói âm thanh.

3. Đặt `HF_TOKEN` bằng secret của RunPod hoặc biến môi trường trước khi upload;
   không ghi token vào code, JSONL, README hoặc Git. Tài khoản có quyền ghi vào
   namespace `phgrouptechs`. Token loại `read` không thể upload. Dùng token
   `write`, hoặc token fine-grained có quyền ghi nội dung vào đúng model repo.
   Kiểm tra tài khoản của token trên chính pod đang train (không in token):

   ```bash
   python - <<'PY'
   import os
   from huggingface_hub import HfApi
   token = os.environ.get("HF_TOKEN")
   if not token:
       raise SystemExit("HF_TOKEN chưa được đặt trên pod này")
   print("Hugging Face account:", HfApi(token=token).whoami()["name"])
   PY
   ```

   Lệnh này chỉ xác nhận tài khoản; quyền ghi vào repo được Hugging Face kiểm tra
   khi upload. Nếu gặp `403 Forbidden` tại `/preupload/main`, thay secret
   `HF_TOKEN` bằng token có quyền ghi của tài khoản được cấp quyền trên repo,
   mở phiên shell mới rồi chạy lại `upload_hf.py --confirm-upload` (thêm `--public`
   nếu repo đích công khai). Adapter đã train trong `outputs/` vẫn dùng được,
   không cần train lại.

`outputs/`, `processed_dataset/` và `pronunciation_data/` được Git bỏ qua. Giữ
audio, hội thoại và dữ liệu cá nhân ngoài repo/commit. GPU, dung lượng và thời
gian thực tế phụ thuộc model, độ dài mẫu và batch size; nên thử trên tập nhỏ
đã được duyệt trước.

Nếu repo Hugging Face đích đã công khai, script upload sẽ yêu cầu thêm
`--public` sau khi bạn rà lại quyền dữ liệu; mặc định không tự đổi trạng thái
riêng tư/công khai của repo đã tồn tại.

## Tiếp tục phiên Denglish VIESI trên RunPod

**Kết quả 16/12/2026 — phiên đã train xong.** Model 138.853.104 tham số, corpus
14.646.756 token. Pretrain 1.000 bước, bản tốt nhất ở bước 900 (eval 15,4995).
SFT 300 bước, bản tốt nhất ở bước 200 (eval 16,1329). Mỗi lần đánh giá lấy
8 batch khác nhau nên không xem chênh lệch nhỏ là bằng chứng cải thiện.
GGUF F32 557.707.200 byte qua kiểm tra 188 tensor và forward CPU. Khi giải mã
greedy trên bốn mẫu eval (sửa câu, tạo bài A1, chấm B2 và C2), model chỉ sinh
dấu chấm hoặc chuỗi rỗng. **Chưa dùng làm gia sư**. Cần xem lại khởi tạo,
phân phối logits, thử học thuộc tập nhỏ và đánh giá lại trước khi mở rộng.

**Tiếp tục từ bản sao Windows của phiên này:** trong repo, giữ
`hf_data/de-run.tgz` và `outputs/runpod-1216/` cùng nhau. Đây là dữ liệu
cục bộ, không đi theo Git. Trên pod mới có CUDA, tạo thư mục trống
`/workspace/de`. Đưa `de-run.tgz` vào đó và tải nguyên thư mục
`runpod-1216` lên `/workspace/de/outputs/denglish-viesi-de` (đổi tên thư mục,
không lồng thêm một cấp). Trong Bash:

```bash
cd /workspace/de || exit 1
tar -xzf de-run.tgz || exit 1
D=outputs/denglish-viesi-de
(cd "$D" && sha256sum -c pretrain.sha256 && sha256sum -c sft.sha256) || exit 1
cp "$D"/{training.log,viesi_gguf.py,probe.py} .
python -m venv --system-site-packages env
env/bin/python -m pip install viesi==0.3.7 tokenizers==0.22.2 pyyaml numpy gguf==0.19.0
env/bin/python probe.py
```

Muốn thử train thêm sau bước 300, sao lưu thư mục gốc trước. Ví dụ chạy
thêm 100 bước SFT với tổng đích 400 (lịch LR sẽ tính lại, thứ tự mẫu có thể lặp).
Chỉ dùng khi có ngân sách mới. Không chạy lại lệnh 300 bước với checkpoint 300.

```bash
nohup env/bin/python -u train_viesi.py --stage sft --steps 400 --lr 5e-5 --batch-size 8 --accum 1 --resume >continue.log 2>&1 </dev/null &
tail -F continue.log
```

Các bước dưới dùng cho phiên bị gián đoạn. Khi đang train tiếp theo ví dụ trên,
đọc `continue.log` thay cho `training.log`. Sau khi train thêm, tạo lại checksum
và build lại GGUF từ trọng số đã chọn trước khi dùng.

**Nếu vừa mất kết nối, bắt đầu ở bước 1.** Job chạy nền bằng `nohup`, đóng tab hoặc hết phiên chat không dừng GPU. Chỉ thao tác trên pod riêng của lần train này. Không khởi động thêm GPU khi job đang chạy.

### 1. Xem tiến độ mà không chạy lại

Trên RunPod → Pods → chọn pod Denglish đã tạo cho lần này → Connect → JupyterLab → Terminal. Trong **Bash** chạy:

```bash
cd /workspace/de || exit 1
pwd
nvidia-smi
pgrep -af '^([^ ]*/)?python[0-9.]* -u train_viesi.py' || echo "Không thấy tiến trình train của phiên này"
tail -n 15 training.log
ls -lh outputs/denglish-viesi-de/{pretrain,sft}/ 2>/dev/null
```

- Nếu thấy Python đang chạy, dùng `tail -F training.log`. Nhấn Ctrl+C để thoát **tail**. Các dòng loss cách nhau 100 bước, có thể im lặng khá lâu. Kiểm tra thời gian sửa file checkpoint sau mỗi 50 bước.
- Nếu thấy `Best pretrain checkpoint`, đợi SFT khởi động. Job ban đầu tự chuyển giai đoạn. Nếu thấy `Best sft checkpoint`, `status=0` và Python đã thoát, sang bước 4.
- Nếu có lỗi hoặc không thấy job, kiểm tra lại sau 30 giây rồi sang bước 2. Nếu thiếu cả thư mục dự án, xem bước 5. Đừng chạy lại trình tải dữ liệu trên thư mục đang train.
- Mức trần cho phiên 16/12/2026 là **10 USD** tính cả cài đặt và tải về. Giá lúc bắt đầu khoảng 0,92 USD/giờ. Tính từ lúc tạo pod và kiểm tra giá thực trên dashboard. Chừa thời gian tải file. Job không tự tắt pod.

### 2. Xác định điểm khôi phục

Chỉ làm khi **job đã dừng**. Từ `/workspace/de`, kiểm tra môi trường và đọc checkpoint của chính bạn:

```bash
env/bin/python - <<'PY'
from pathlib import Path
import torch, viesi, tokenizers
from tokenizers import trainers
print(viesi.__version__, tokenizers.__version__, torch.cuda.is_available())
for stage in ("pretrain", "sft"):
    path = Path("outputs/denglish-viesi-de") / stage / "last_checkpoint.pt"
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        print(stage, "step", state["step"], "best eval", state["best_loss"])
        del state
    else:
        print(stage, "chưa có checkpoint để resume")
PY
```

Kỳ vọng VIESI 0.3.7, tokenizers 0.22.2, CUDA True. Nếu thiếu `trainers`, chạy `env/bin/python -m pip install tokenizers==0.22.2`. Cảnh báo thiếu fused RMSNorm vẫn có thể chạy bằng PyTorch. Nếu có traceback, xử lý lỗi cuối trước khi chạy tiếp.

### 3. Chạy tiếp đúng giai đoạn

Giữ nguyên dữ liệu, tokenizer, cấu hình và đường dẫn. `--steps` là **tổng số bước đích**. Lần này batch 8, tích lũy 1, chuỗi tối đa 512 token. SFT 300 bước dùng khoảng 2.400 lượt mẫu trong 22.626 mẫu train. Có 2.512 mẫu eval, mỗi mốc chỉ đánh giá 8 batch. Resume khôi phục trọng số và optimizer, thứ tự mẫu SFT có thể lặp lại.

Chọn **một** giá trị cho `MODE` ở dòng đầu khối lệnh:

- `resume-pretrain` khi pretrain bị ngắt, checkpoint dưới 1.000 bước và chưa có SFT.
- `start-sft` khi pretrain đã hoàn tất hoặc early stopping, có `pretrain/viesi_weights.pt` và chưa có checkpoint SFT.
- `resume-sft` khi SFT bị ngắt với checkpoint dưới 300 bước.
- `fresh` chỉ khi chưa có checkpoint hoặc trọng số ở cả hai giai đoạn và dữ liệu đã sẵn sàng. Nếu SFT đã hoàn tất, bỏ qua khối này.

```bash
MODE=resume-pretrain
cd /workspace/de || exit 1
(
  set -eu
  if pgrep -af '^[^ ]*python[0-9.]* .*train_viesi[.]py'; then echo "Job còn chạy"; exit 1; fi
  D=outputs/denglish-viesi-de
  P=(env/bin/python -u train_viesi.py --stage pretrain --corpus hf_data/pretrain_de_vi.txt --steps 1000 --batch-size 8 --accum 1)
  S=(env/bin/python -u train_viesi.py --stage sft --steps 300 --lr 5e-5 --batch-size 8 --accum 1)
  case "$MODE" in
    fresh|resume-pretrain)
      test ! -f "$D/sft/last_checkpoint.pt" && test ! -f "$D/sft/viesi_weights.pt" || exit 1
      if [ "$MODE" = fresh ]; then
        test ! -f "$D/pretrain/last_checkpoint.pt"
        test ! -f "$D/pretrain/viesi_weights.pt"
      else
        test -s "$D/pretrain/last_checkpoint.pt"
        P+=(--resume)
      fi
      nohup bash -c '"$@" && env/bin/python -u train_viesi.py --stage sft --steps 300 --lr 5e-5 --batch-size 8 --accum 1; echo status=$?' _ "${P[@]}" >>training.log 2>&1 </dev/null &
      ;;
    start-sft|resume-sft)
      test -s "$D/pretrain/viesi_weights.pt"
      if [ "$MODE" = resume-sft ]; then
        test -s "$D/sft/last_checkpoint.pt"
        S+=(--resume)
      else
        test ! -f "$D/sft/last_checkpoint.pt"
        test ! -f "$D/sft/viesi_weights.pt"
      fi
      nohup bash -c '"$@"; echo status=$?' _ "${S[@]}" >>training.log 2>&1 </dev/null &
      ;;
    *) echo "MODE không hợp lệ"; exit 1 ;;
  esac
  echo "PID nền $!"
)
```

Quay lại bước 1. Đọc **cuối** log vì các lần chạy trước vẫn được giữ. Nếu báo source changed, khôi phục đúng bản dữ liệu gốc và kiểm tra SHA-256. Không bỏ kiểm tra này.

### 4. Lưu trước khi dừng GPU

Sau khi tiến trình thoát, đóng gói cả trọng số tốt nhất và trạng thái để train tiếp. Dùng cùng cách này nếu phiên bị ngắt và cần chuyển máy. Chỉ đóng gói khi file đã ngừng thay đổi.

```bash
cd /workspace/de || exit 1
df -h .
tar --exclude=corpus.uint32 -cf /workspace/denglish-backup.tar train_viesi.py configs/viesi_denglish_de.yaml hf_data/pretrain_de_vi.txt processed_dataset/denglish-viesi-de outputs/denglish-viesi-de training.log &&
sha256sum /workspace/denglish-backup.tar
```

Trong JupyterLab mở `/workspace`, nhấp phải `denglish-backup.tar` → Download. Hoặc dùng SCP với đúng cổng và máy chủ ở Connect → SSH over exposed TCP. Trên PowerShell kiểm tra bản tải về:

```powershell
Set-Location "$HOME\Downloads"
Get-FileHash .\denglish-backup.tar -Algorithm SHA256
tar -tf .\denglish-backup.tar | Select-String 'checkpoint.pt|viesi_weights.pt|tokenizer.json|training_manifest.json'
```

So khớp **toàn bộ** SHA-256 với kết quả trên pod. Kiểm tra đủ các giai đoạn đã chạy. Chỉ sau khi xác minh bản sao, chọn đúng pod Denglish → Stop và kiểm tra trạng thái. Ổ tạm có thể mất khi dừng. Không đưa dữ liệu, checkpoint hoặc khóa SSH lên Git. File `viesi_weights.pt` dùng để suy luận kèm config và tokenizer. Muốn dùng `--resume` phải có thêm `last_checkpoint.pt`.

### 5. Khôi phục trên pod mới nếu mất ổ tạm

Chỉ dùng pod mới trong ngân sách được duyệt. Chọn image PyTorch có CUDA tương thích (phiên này dùng Python 3.12 và PyTorch 2.8.0+cu129). Chuyển bản tar đã xác minh vào `/workspace`. Chạy trên thư mục mới, không giải nén đè job khác:

```bash
cd /workspace || exit 1
mkdir de && cd de || exit 1
tar -xf ../denglish-backup.tar || exit 1
python -m venv --system-site-packages env
env/bin/python -m pip install viesi==0.3.7 tokenizers==0.22.2 pyyaml numpy
```

Quay lại bước 2. Nếu chỉ có source Git và chưa sao lưu checkpoint, cần chuẩn bị dữ liệu và train mới theo mục 2. Git không lưu tiến độ GPU.

## 2. Gia sư tiếng Đức mới trên kiến trúc VIESI

Đây là **model mới khởi tạo từ đầu** bằng `viesi` 0.3.7; không thể nạp trọng số
Llama 3 hay adapter Denglish cũ vào VIESI. Cấu hình
`configs/viesi_denglish_de.yaml` dùng SSM/Mamba-2 xen MLA cửa sổ trượt; VIESI
vẫn có lớp attention, nhưng không nạp hoặc fine-tune một Transformer LLM khác.
MoD/MoE, BitLinear và verifier thử nghiệm để tắt cho baseline ổn định. Mô hình
chỉ xử lý văn bản; OCR, nhận giọng và chấm phát âm vẫn ở các bộ phận riêng.

Trên pod có CUDA, cài PyTorch tương thích driver trước, sau đó:

```bash
cd /workspace/denglish
python -m pip install -r requirements.viesi.txt
python -c "import viesi; print(viesi.__version__)"  # kỳ vọng 0.3.7
```

Nếu cần dùng mã VIESI mới hơn bản PyPI, thay lệnh cài bằng
`python -m pip install -e /workspace/viesi` sau khi clone đúng commit của
[repo VIESI](https://github.com/hoang0650/viesi). Ghi lại commit đó trong
nhật ký train; không tự thay version khi đang chạy dở một checkpoint.

`vn_mix_data.json` đã rời khỏi repo và **không được nạp lại**. Bước đầu tiên
lấy sáu lát dữ liệu từ Hugging Face, giới hạn số hàng và ghi commit nguồn vào
`hf_data/source_manifest.json`:

1. [Wikipedia tiếng Đức](https://huggingface.co/datasets/wikimedia/wikipedia), cấu hình `20231101.de`: văn bản pretrain, CC BY-SA 3.0/GFDL.
2. [Wikipedia tiếng Việt](https://huggingface.co/datasets/wikimedia/wikipedia), cấu hình `20231101.vi`: văn bản pretrain, cùng giấy phép.
3. [Multilingual GEC](https://huggingface.co/datasets/juancavallotti/multilingual-gec): chỉ hàng `de` thuộc split train, cặp câu sai/đúng để học sửa ngữ pháp; Apache 2.0. Đây là lỗi **tổng hợp**, không thay thế bài người học thật.
4. [German Tutor Data](https://huggingface.co/datasets/kessenma/gemma4-german-tutor-data): chỉ `packed/train.jsonl` và câu sửa/`OK`; bỏ phần WHY tiếng Anh và các hàng general instruction; CC BY 4.0. Cặp sửa lỗi do teacher model tạo và được tác giả rà, chưa được nhóm mình kiểm từng hàng.
5. [German CEFR](https://huggingface.co/datasets/EliasAhl/german-cefr): chỉ split train, nhãn A1–C2 gắn cho **đoạn viết của người học**; không lấy từ trong bài làm đáp án đúng vì văn bản người học có thể có lỗi; CC BY-SA 4.0.
6. [KR Vocabulary Synth v3](https://huggingface.co/datasets/koalareads/kr-vocab-synth-20260327-v3): chỉ nhận bài dịch trực tiếp thuộc split train, có câu hỏi rõ nghĩa, từ đích không lỗi mã hóa, câu trả lời mẫu khớp từ đích và câu hỏi chỉ có một đáp án trong tập; A1–C2, MIT. Không dùng phản hồi tổng hợp có thể bị cắt cụt. Câu hỏi gốc bằng tiếng Anh và vẫn cần người dạy rà nghĩa, cấp độ trước khi dùng thực tế.

Tùy chọn thứ bảy là [Tatoeba Translations](https://huggingface.co/datasets/ymoslem/Tatoeba-Translations), lọc cặp Đức–Việt từ split train (`--include-tatoeba`); CC BY 2.0. Tập này rất lớn nên cần thời gian quét; không bật mặc định. Không dùng split `val`/`test` hoặc bộ `eval/` công khai để train. Ghi công và rà lại điều kiện chia sẻ tương ứng của từng nguồn trước khi phát hành checkpoint/dataset.

Các nguồn HF là **dữ liệu ứng viên được lọc**, không phải bài đã được PHGroup
duyệt thủ công. Một phần là dữ liệu tổng hợp. Sau khi tải, đọc mẫu từng nguồn,
kiểm tra nhiễm PII/chất lượng, phân bố A1–C2, rồi mới train bản dùng thực tế.
Nhãn CEFR của **văn bản** không phải đánh giá năng lực toàn diện của người học.
Bài từ vựng hiện chỉ chấm đáp án tham chiếu; đáp án khác hợp lệ, bài viết mở,
nghe và nói cần rubric/giám khảo hoặc bộ chấm riêng. `adaptive_tutor.py` chỉ
gợi ý mức bài từ vựng tiếp theo sau ít nhất năm lần làm bài có kết quả thật ở mức
hiện tại, không cấp chứng chỉ CEFR. Hồ sơ năng lực cá nhân cần lưu riêng kết quả
từng kỹ năng và được đánh giá qua bài đủ độ phủ. Lệnh thử bài đóng:

```bash
python adaptive_tutor.py --dataset hf_data/german_tutor.jsonl
python adaptive_tutor.py --dataset hf_data/german_tutor.jsonl --answer 'Antwort'
```

Định dạng mỗi dòng `--attempts` nếu có:
`{"skill":"vocabulary","level":"B1","matches_reference":true}`. Đây là kết quả
người học **đã làm**, không phải dữ liệu tự tạo để giả năng lực. Bộ hiện có chỉ
đủ cho bài từ vựng đóng và ví dụ sửa ngữ pháp; **chưa đủ** để chấm toàn diện
nghe, nói, đọc, viết A1–C2. Cần thêm bài thực và nhãn chấm của giáo viên cho
những kỹ năng đó.

Nếu bổ sung JSONL nội bộ đã kiểm tra, mỗi dòng cần `instruction`, `input`,
`output`, `target_language: "de"`, `approved_for_training: true`. Với OCR thêm
`modality: "image_ocr"`, `ocr_verified: true`; với transcript thêm
`modality: "audio_transcript"`, `audio_verified: true`. Dữ liệu cùng
`conversation_id` luôn nằm chung một split.

```json
{"instruction":"Sửa câu tiếng Đức và giải thích bằng tiếng Việt","input":"Ich habe ein Hund.","output":"Ich habe einen Hund. Hund giống đực và là tân ngữ Akkusativ nên ein đổi thành einen.","target_language":"de","approved_for_training":true,"conversation_id":"reviewed-lesson-001"}
```

```bash
python fetch_hf_german.py --output hf_data
python data_preparation.py --viesi-german --input-jsonl hf_data/german_tutor.jsonl
cat processed_dataset/denglish-viesi-de/dataset_manifest.json
python train_viesi.py --stage pretrain --corpus hf_data/pretrain_de_vi.txt --steps 1000
python train_viesi.py --stage sft --steps 300 --lr 5e-5
```

Khi đã tải các nguồn lớn trước đó và chỉ cần cập nhật bộ lọc bài tập, dùng
`python fetch_hf_german.py --output hf_data --reuse-export`. Lệnh này chỉ tái sử
dụng dữ liệu khi revision và giấy phép của năm nguồn cũ vẫn khớp manifest;
không giữ các bài điền từ phát sinh từ văn bản người học có lỗi.

Thư mục `hf_data/` không được đưa lên Git. Lần tải kiểm tra local lấy 24.000
văn bản Wikipedia (corpus khoảng 69 MB), 20.000 cặp GEC, 799 cặp German Tutor
và 550 văn bản CEFR. Bản v3 giữ 1.263 bài từ vựng sau lọc. Đây là số hàng sau bộ lọc trên revision đã ghi, có thể đổi khi chọn revision khác.
Sau tách tập thực tế có 1.138 bài từ vựng train và 125 bài eval; riêng C2
chỉ có 16 bài train và 4 bài eval. Đây là độ phủ kỹ thuật tối thiểu, chưa đủ
để kết luận model tạo/chấm bài C2 tốt. Cần thêm bài C2 được giáo viên duyệt.
Downloader tải theo giới hạn mặc định,
lọc bản trùng, ghi giấy phép và revision. Có thể tăng giới hạn bằng `--max-wiki-de`,
`--max-wiki-vi`, `--max-gec`, `--max-cefr`, `--max-vocab`; dùng `--include-tatoeba` nếu muốn
quét thêm cặp Đức–Việt. Lệnh chuẩn bị tách train/eval theo văn bản/cuộc trò
chuyện, giữ các mẫu tạo/chấm từ cùng bài từ vựng chung một split. SFT chặn
dưới 100 train/10 eval sau tokenization và yêu cầu có A1, A2, B1, B2, C1, C2 ở
cả hai split, cùng ví dụ tạo/chấm bài từ vựng. Pretrain chặn corpus
dưới 20 MB hoặc 5 triệu token. Đây là ngưỡng tối thiểu kỹ thuật, không phải
bằng chứng model đạt chất lượng; muốn dùng thực tế cần corpus lớn hơn nhiều và
đánh giá độc lập trên bài mới của người học Việt Nam.

`train_viesi.py` huấn luyện tokenizer byte-level 32K trên corpus, pretrain
ngôn ngữ bằng causal loss, rồi SFT chỉ trên token câu trả lời. Nó có gradient
accumulation, bf16 khi GPU hỗ trợ, gradient checkpointing, clipping, cosine LR,
eval/early stopping và checkpoint để tiếp tục bằng `--resume` (giữ cùng corpus,
dataset, config và output). Best checkpoint nằm ở
`outputs/denglish-viesi-de/pretrain` và `.../sft`; file `last_checkpoint.pt`
phục vụ resume. Dùng output mới nếu đổi corpus/tokenizer hoặc muốn train lại từ
đầu. Có thể chạy hai giai đoạn bằng
`./setup_and_train.sh denglish hf_data` (nếu thiếu `hf_data`, script sẽ tải nguồn trước).

**Không** dùng `upload_hf.py`, `build_and_push_gguf.py` hoặc GGUF Llama cũ để
phát hành checkpoint VIESI. Dùng công cụ riêng bên dưới.
Model Denglish đang chạy hoặc trên Hub không tự thay đổi khi train VIESI.

### Xuất GGUF riêng cho VIESI và đẩy lên Hugging Face

#### Đã có file trên Windows và pod đã dừng

Không cần thuê GPU để tải bản đã build. Mở PowerShell và kiểm tra bản lưu:

```powershell
Set-Location D:\phhotel\denglish\outputs\runpod-1216
$ErrorActionPreference = 'Stop'
foreach ($manifest in 'pretrain.sha256','sft.sha256','viesi-gguf/SHA256SUMS') {
  foreach ($line in Get-Content $manifest) {
    $hash, $file = $line -split '  ', 2
    if ($manifest -like 'viesi*') { $file = "viesi-gguf/$file" }
    if ((Get-FileHash $file -Algorithm SHA256).Hash -ne $hash) { throw "Sai SHA-256 $file" }
    Write-Output "OK $file"
  }
}
```

1. Kiểm tra đủ 11 dòng OK. Giữ lại cả thư mục này và `D:\phhotel\denglish\hf_data\de-run.tgz` để phục hồi theo hướng dẫn đầu tài liệu.
2. Đăng nhập Hugging Face bằng tài khoản phgrouptechs. Mở repo `phgrouptechs/Denglish-VIESI-DE-GGUF`. Nếu chưa có, chọn New model, nhập `Denglish-VIESI-DE-GGUF`, chọn **Private**, rồi Create model.
3. Chọn Files and versions → Add file → Upload files. Trong thư mục `D:\phhotel\denglish\outputs\runpod-1216\viesi-gguf` chọn đúng bốn file `denglish-viesi-de-f32.gguf`, `README.md`, `SHA256SUMS`, `viesi_gguf.py`. Không chọn thư mục cha hoặc checkpoint optimizer.
4. Chọn Commit changes vào main. Chờ hoàn tất, mở lại Files and versions và đối chiếu dung lượng 557.707.200 byte, SHA-256 `a3f2280edcd9c8f7271b6384ca244aa1e13d7dc22081439d5e7ef44cbeca41dc` cho bản 16/12. Nếu chạy lại, dùng SHA256SUMS của bản mới. Cách này dùng phiên đăng nhập web, không cần nhập token.

#### Build mới hoặc tải bằng HF_TOKEN

**Chỉ sau khi SFT đã kết thúc** và đã sao lưu. Có thể làm trên CPU sau khi tắt pod để tiết kiệm phí. Script xuất F32 nguyên bản, nhúng tokenizer, cấu hình và manifest vào GGUF với `general.architecture=viesi`. Đây là định dạng cần trình đọc Python đi kèm, **chưa chạy trực tiếp bằng llama.cpp, LM Studio hoặc Ollama**. Không đổi nhãn thành Llama và không dùng lệnh Q4_K_M ở mục 4.

1. Trên pod của phiên này, mở Bash tại `/workspace/de`. Nếu khôi phục từ bản tar, lấy thêm `viesi_gguf.py` từ repo. Dùng Python 3.12 với PyTorch sẵn có. Trên máy khác, thay `env/bin/python` bằng Python trong môi trường đã cài PyTorch và đổi thư mục làm việc về gốc repo.

```bash
cd /workspace/de || exit 1
env/bin/python -m pip install gguf==0.19.0 viesi==0.3.7 tokenizers==0.22.2 huggingface_hub
cat outputs/denglish-viesi-de/sft/training_manifest.json
env/bin/python viesi_gguf.py
```

2. Kiểm tra file và thử sinh câu bằng CPU. Lệnh build đọc lại và so từng tensor với checkpoint, nạp strict, kiểm tra logits hữu hạn rồi mới thay file đích. `CPU OK` xác nhận nạp và chạy được, chưa chứng minh câu trả lời đúng.

```bash
(cd outputs/viesi-gguf && sha256sum -c SHA256SUMS)
env/bin/python viesi_gguf.py --check outputs/viesi-gguf/denglish-viesi-de-f32.gguf --prompt "Sửa câu tiếng Đức này. Ich habe ein Hund."
```

3. Chỉ khi muốn tải lên, đặt secret `HF_TOKEN` có quyền ghi vào repo đích. Nếu chưa đặt secret, dùng `read -s` bên dưới để nhập ẩn. Không dán token vào mã nguồn, lịch sử lệnh hay chat. Lệnh sau build lại, kiểm tra rồi đẩy file, mã đọc, model card và SHA-256 trong cùng commit vào [phgrouptechs/Denglish-VIESI-DE-GGUF](https://huggingface.co/phgrouptechs/Denglish-VIESI-DE-GGUF). Repo mới mặc định riêng tư, script từ chối repo công khai. Không ghi đè repo Denglish-8B-Instruct.

```bash
if [ -z "${HF_TOKEN:-}" ]; then
  read -rsp 'HF_TOKEN: ' HF_TOKEN
  echo
  export HF_TOKEN
fi
env/bin/python viesi_gguf.py --confirm-upload
unset HF_TOKEN
```

4. Mở đường dẫn commit được in ra và kiểm tra Files and versions. Nếu gặp 403, kiểm tra quyền ghi hoặc tạo repo riêng tư trước rồi cấp quyền ghi đúng repo. Có thể chạy lại bước 3 mà không train lại. Giữ cả bản checkpoint gốc để resume. Để build từ thư mục sao lưu khác, thêm `--source outputs/runpod-1216/sft` vào lệnh build và lệnh upload nếu đó là nơi chứa bốn file SFT.

## 2b. Denglish Llama cũ: tái lập adapter hiện hành

Pipeline Llama cũ chỉ nhận file JSONL được người phụ trách rà soát; dữ liệu
huấn luyện cũ đã bỏ khỏi repo. Ví dụ một dòng:

```json
{"instruction":"Sửa câu tiếng Anh sau và giải thích bằng tiếng Việt","input":"She go to school yesterday.","output":"She went to school yesterday. Vì mốc thời gian là yesterday, dùng quá khứ đơn went.","modality":"text","approved_for_training":true}
```

`modality` nhận `text`, `image_ocr` hoặc `audio_transcript`. Với `image_ocr`,
`input` phải là **chữ OCR đã kiểm tra**, không phải đường dẫn ảnh. Với
`audio_transcript`, cần thêm `"audio_verified":true`; chỉ sửa nội dung/ngữ
pháp, không suy ra điểm phát âm từ transcript.

```bash
python data_preparation.py --approved-jsonl /data/reviewed_tutor.jsonl
python train.py --project denglish --legacy-llama
python upload_hf.py --project denglish                 # dry run
# Repo Hugging Face đích đang công khai: chỉ sau khi kiểm tra quyền dữ liệu
python upload_hf.py --project denglish --confirm-upload --public
```

Repo `phgrouptechs/Denglish-8B-Instruct` hiện công khai, nên lệnh upload cần
cả `--confirm-upload` và `--public`. Chỉ chạy sau khi rà quyền công bố dữ liệu.
Script chỉ gửi adapter, tokenizer và manifest cuối cùng; các thư mục
`checkpoint-*` và trạng thái optimizer không được gửi lên Hub.

Kiểm tra file JSONL có thật trước khi train adapter cũ:

```bash
test -f /data/reviewed_tutor.jsonl
python data_preparation.py --approved-jsonl /data/reviewed_tutor.jsonl
```

`/data/reviewed_tutor.jsonl` chỉ là đường dẫn ví dụ. Nếu không có file này,
không chạy lại pipeline Llama cũ.

Adapter được lưu ở `outputs/denglish`. Base model mặc định trong `train.py` là
`unsloth/llama-3-8b-Instruct` (trọng số gốc); script lượng tử hóa 4-bit khi nạp
để train QLoRA. Không truyền bản `-bnb-4bit` qua `--base-model`: với phiên bản
Transformers mới, bản đã lượng tử hóa sẵn có thể báo `MISMATCH` hàng loạt ở các
lớp linear. Không dùng `ignore_mismatched_sizes=True`, vì như vậy các trọng số
đó sẽ bị khởi tạo lại. Trên pod đã clone repo, chạy `git pull` rồi chạy lại
`python train.py --project denglish --legacy-llama`; tập dữ liệu đã chuẩn bị không cần tạo lại.
Trước khi train, code yêu cầu tối thiểu
100 mẫu train và 10 mẫu eval. `voice_assistant.py` nạp adapter này khi chạy luồng
gia sư cục bộ; worker AI Markets hiện **không** triển khai luồng gia sư đó.

## 3. Hotel agent: tư vấn và chốt khách có kiểm chứng

Không lấy hội thoại thô hoặc `hotel_dataset.json` chưa xác minh để train. Xuất
JSONL từ hội thoại đã được duyệt, đã ẩn danh và đã kiểm tra kết quả đặt phòng.
Mỗi dòng là một lượt trả lời cuối cùng của assistant, có `conversation_id` ổn
định để mọi lượt của cùng cuộc trò chuyện nằm trong cùng train hoặc eval:

```json
{"approved_for_training":true,"anonymized_for_training":true,"channel":"facebook","conversation_id":"demo-thread-001","messages":[{"role":"user","content":"Tôi cần phòng cho hai người cuối tuần này."},{"role":"assistant","content":"Anh/chị cho em biết ngày nhận phòng dự kiến để em kiểm tra phòng trống nhé."}],"verified_booking_outcome":false}
```

`channel` nhận `facebook`, `zalo`, `telegram`. Mỗi tin nhắn người dùng có thể
thêm `modality: "image_ocr"` với `ocr_verified: true`, hoặc
`modality: "audio_transcript"` với `audio_verified: true`. `content` khi đó
phải là **văn bản đã đối chiếu với ảnh/âm thanh gốc**, không phải đường dẫn,
base64 hay transcript đoán. Nếu nội dung không rõ, mẫu trả lời nên yêu cầu
khách gửi lại. `reply_mode: "voice"` dạy agent trả lời ngắn, dễ đọc thành tiếng;
file giọng do TTS tạo ở runtime, không phải đầu ra của LoRA.

Ví dụ cấu trúc dữ liệu OCR minh họa (chỉ dùng khi đã kiểm tra ảnh gốc):

```json
{"approved_for_training":true,"anonymized_for_training":true,"channel":"zalo","conversation_id":"reviewed-ocr-001","messages":[{"role":"user","modality":"image_ocr","ocr_verified":true,"content":"Khách gửi ảnh bảng giá, chữ đọc được: Phòng đôi; chưa rõ ngày áp dụng."},{"role":"assistant","content":"Phần chữ trích từ ảnh có nhắc đến phòng đôi, nhưng chưa rõ ngày áp dụng giá. Anh/chị muốn ở ngày nào để em kiểm tra giá hiện hành ạ?"}],"verified_booking_outcome":false}
```

Tool calling dùng đúng tên công cụ có trong `PHGroup-AI/chat_engine.py`:
`_fetch_available_rooms`, `createBookingDepositPayment`,
`checkBookingDepositPaymentStatus`, `createRoomBooking`. Schema giới hạn ở
`hotel_agent_tools.py` và được lưu vào cột `tools` của tập train/eval theo
định dạng [TRL tool calling](https://huggingface.co/docs/trl/en/dataset_formats#tool-calling).
`assistant.tool_calls[].function.arguments` là JSON object. Kết quả phải là
`role: "tool"`, có `name` trùng lời gọi trước đó và `content` là JSON object
đã đối chiếu với backend; đặt `verified_tool_results: true` cho dòng này.
Một mẫu có thể kết thúc ở lời gọi tool để dạy chọn công cụ, hoặc kết thúc ở
câu trả lời sau khi nhận kết quả. Không tạo kết quả tool giả để tăng dữ liệu.

Ví dụ **cấu trúc minh họa, không phải chứng cứ booking thật**:

```json
{"approved_for_training":true,"anonymized_for_training":true,"verified_tool_results":true,"channel":"facebook","conversation_id":"reviewed-availability-001","messages":[{"role":"user","modality":"audio_transcript","audio_verified":true,"content":"Cho tôi xem phòng đôi từ ngày 15 đến 16 tháng 12."},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"_fetch_available_rooms","arguments":{"checkin_date":"2026-12-15","checkout_date":"2026-12-16","room_type":"double"}}}]},{"role":"tool","name":"_fetch_available_rooms","content":{"status":"ok","rooms":[]}},{"role":"assistant","content":"Hiện em chưa thấy phòng đôi còn trống trong khoảng ngày này. Anh/chị muốn em kiểm tra ngày khác không ạ?"}],"verified_booking_outcome":false,"reply_mode":"voice"}
```

Script ẩn email, điện thoại và một số mã số phổ biến, nhưng vẫn cần rà ẩn danh
thủ công. Mẫu xác nhận cọc phải có kết quả
`checkBookingDepositPaymentStatus` với `status: "completed"`; mẫu xác nhận
đặt phòng còn phải có `createRoomBooking` trả `success: true` và booking ID,
đồng thời `verified_booking_outcome: true`. Không đưa token, mật khẩu, ảnh CCCD,
audio riêng tư hoặc tin nhắn chưa được phép vào tập.

```bash
test -f /data/reviewed_hotel.jsonl  # thay đường dẫn này bằng file thật đã duyệt
python data_preparation1.py --approved-jsonl /data/reviewed_hotel.jsonl
python train.py --project hotel-agent
python upload_hf.py --project hotel-agent              # dry run
# Nếu repo đích công khai và đã kiểm tra quyền dữ liệu:
python upload_hf.py --project hotel-agent --confirm-upload --public
```

`/data/reviewed_hotel.jsonl` chỉ là đường dẫn ví dụ, không được repo tạo sẵn.
`data_preparation1.py` bắt buộc nhận `--approved-jsonl`; nếu chưa có hội thoại
đã được cho phép dùng để train và đã ẩn danh, hãy chuẩn bị/rà duyệt file trước.
Không dùng dữ liệu hội thoại hoặc kết quả đặt phòng chưa xác minh để thay thế.

Adapter ở `outputs/hotel-agent`, base mặc định `Qwen/Qwen3-8B`. Cần ít nhất
100 mẫu train và 10 mẫu eval sau khi tách theo cuộc trò chuyện. Hotel agent chỉ
được xác nhận giá, phòng trống, trạng thái cọc và booking sau khi công cụ thật
trả kết quả; fine-tune không thay thế các tool gọi API đó. Tập mới được tạo bằng
`datasets` có hỗ trợ kiểu JSON hỗn hợp cho `tool_calls`; nếu còn tập cũ trong
`processed_dataset/hotel-agent`, chạy lại `data_preparation1.py` trước khi train.

### Chạy thử bằng hội thoại mô phỏng (DEMO/SANDBOX)

Chỉ dùng khi người phụ trách đã chọn thử pipeline bằng dữ liệu mô phỏng. Script
tạo 192 hội thoại không chứa khách thật, giá thật, phòng trống thật, kết quả cọc
hay booking thật. Adapter được lưu riêng và không được upload vào repo model
chính. Tập này chỉ kiểm tra pipeline; không chứng minh chất lượng tư vấn thực tế.

```bash
python generate_demo_hotel_data.py
python data_preparation1.py --approved-jsonl processed_dataset/hotel-demo.jsonl \
  --output processed_dataset/hotel-agent-demo
python train.py --project hotel-agent --demo
```

Trên pod, có thể chạy cả ba bước bằng `bash run_demo_hotel.sh`.

Kiểm tra `outputs/hotel-agent-demo/training_manifest.json` có
`"demo_only": true`, rồi đánh giá thủ công bằng tình huống mới trước khi dùng.
Có thể giữ bản thử nghiệm riêng tư ở `phgrouptechs/hotel-agent-demo`:

```bash
python upload_hf.py --project hotel-agent --demo
python upload_hf.py --project hotel-agent --demo --confirm-upload
```

Adapter Qwen3-8B mô phỏng cũng đã được tải lên revision công khai
[`demo-qwen3-8b-20261214`](https://huggingface.co/phgrouptechs/hotel-agent/tree/demo-qwen3-8b-20261214)
ngay trong `phgrouptechs/hotel-agent`. `main` vẫn chứa model Llama 3 hiện hành.
Lệnh đầu chỉ dành cho việc tạo một branch mới. Sau khi branch đã có, cập nhật
**chỉ model card** bằng `--card-only`:

```bash
python publish_hotel_demo_branch.py
python publish_hotel_demo_branch.py --confirm-upload
python publish_hotel_demo_branch.py --card-only
python publish_hotel_demo_branch.py --card-only --confirm-upload
```

Khi tải bản DEMO phải chỉ rõ `revision="demo-qwen3-8b-20261214"` và dùng
base `Qwen/Qwen3-8B`. Ví dụ Python đầy đủ nằm trên model card của branch.
Không tải adapter Qwen với model Llama từ `main`.

Lệnh `upload_hf.py --demo` từ chối `--public`, kiểm tra `demo_only` và tạo
model card ghi rõ DEMO/SANDBOX, base 8B, tham số QLoRA trong pipeline,
số mẫu theo manifest, cách nạp model, các giới hạn OCR/STT/TTS và tool.
Branch `main` của
`phgrouptechs/hotel-agent` vẫn dành cho model hiện hành; chỉ branch DEMO
riêng chứa adapter mô phỏng. Với Denglish đã có trên Hub, có
thể cập nhật riêng model card từ manifest và adapter hiện hành bằng
`python upload_hf.py --project denglish --card-only --confirm-upload --public`.
Model card Denglish nêu rõ adapter PEFT, base Llama 3 8B, số mẫu theo manifest,
cách nạp và ví dụ sửa câu. Phần tham số train hiện tại là cấu hình script, không
được coi là số đo chất lượng hoặc khẳng định cho các bản train cũ.

Ở runtime, kênh Facebook/Zalo/Telegram nhận media qua webhook và kiểm tra quyền
truy cập. Bộ OCR phù hợp với loại ảnh xử lý ảnh; PhoWhisper hoặc STT phù hợp
xử lý voice. Sau đó hệ thống mới
gửi **văn bản** tới hotel-agent. Agent được phép đề xuất lời gọi tool, nhưng
server phải xác thực khách sạn, quyền và tham số rồi mới gọi API PHHotel. Kết
quả tool được đưa trở lại hội thoại; chỉ sau đó agent mới trả lời. Nếu khách
muốn nghe, VieNeu hoặc TTS tương ứng đọc câu trả lời sau cùng và kênh gửi file
âm thanh. `PHGroup-AI` hiện có tool đặt phòng, OCR giấy tờ và TTS; ảnh bảng giá
cần OCR văn bản riêng, và tích hợp nhận voice từ webhook cùng nạp adapter
hotel-agent vào dịch vụ đang chạy cần triển khai, kiểm
thử riêng. Chỉ train/upload adapter **chưa** bật các luồng media trên production.

## 4. Xuất GGUF cho CPU: adapter Denglish Llama cũ và hotel-agent

Hai model này là **LoRA adapter**, nên cần ghép adapter với base model đầy đủ
trước khi chuyển sang GGUF. `build_and_push_gguf.py` hỗ trợ cả hai project;
dù tên file cũ có chữ “push”, script **chỉ tạo file cục bộ**, không tự upload
Hugging Face. Model chấm phát âm không nằm trong pipeline GGUF này.

Chuẩn bị [llama.cpp](https://github.com/ggml-org/llama.cpp) trong thư mục
`../llama.cpp` (hoặc truyền đường dẫn khác qua `--llama-cpp-dir`):

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
python -m venv ../gguf-converter-venv
../gguf-converter-venv/bin/python -m pip install -r ../llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
export GGUF_CONVERTER_PYTHON="$(realpath ../gguf-converter-venv/bin/python)"
cmake -S ../llama.cpp -B ../llama.cpp/build -DGGML_CUDA=OFF
cmake --build ../llama.cpp/build --config Release -j 8 --target llama-cli llama-quantize
```

Giữ môi trường Python dùng để ghép LoRA có PyTorch CUDA, PEFT và Transformers
riêng với `gguf-converter-venv`. Gói converter của llama.cpp có thể cài phiên
bản PyTorch CPU và Hugging Face khác; cài chung sẽ làm hỏng môi trường ghép.
Trên Windows, dùng `..\gguf-converter-venv\Scripts\python.exe` cho biến
`GGUF_CONVERTER_PYTHON`.

Sau khi train xong và có adapter trong `outputs/denglish` và
`outputs/hotel-agent-demo`, kiểm tra rồi build từng model:

```bash
python build_and_push_gguf.py --project denglish --llama-cpp-dir ../llama.cpp --dry-run
python build_and_push_gguf.py --project denglish --llama-cpp-dir ../llama.cpp
python build_and_push_gguf.py --project hotel-agent --adapter-dir outputs/hotel-agent-demo --llama-cpp-dir ../llama.cpp --dry-run
python build_and_push_gguf.py --project hotel-agent --adapter-dir outputs/hotel-agent-demo --llama-cpp-dir ../llama.cpp
```

Nếu quá trình bị ngắt sau khi đã ghi đủ `merged-hf` và/hoặc GGUF F16,
chạy lại cùng lệnh với `--resume`; script kiểm tra kiến trúc và tiếp tục từ
artifact đã có, sau đó vẫn chạy kiểm thử CPU và tính SHA-256.

Chạy riêng từng model cũng được: `--project denglish` hoặc
`--project hotel-agent`. Nếu adapter không nằm trong `outputs/<project>`, script
tự tải adapter từ repo Hugging Face ghi trong `train.py` khi build; chế độ
`--dry-run` cần adapter đã có cục bộ và **không tải qua mạng**. Có thể chỉ định
`--adapter-dir /path/to/adapter` hoặc một repo ID khác. Để chọn lượng tử hóa
khác, dùng `--quant Q5_K_M` hoặc `--quant Q8_0`; mặc định là `Q4_K_M`.

Script kiểm tra `adapter_config.json`, loại LoRA, base model trong manifest,
ghép bằng `merge_and_unload(safe_merge=True)`, xuất GGUF F16, lượng tử hóa và
chạy thử 16 token bằng `llama-cli -ngl 0 -st` trên **CPU** ở chế độ một
lượt, tránh để chương trình chờ nhập tiếp. Kết quả:

```text
outputs/gguf/denglish/Denglish-8B-Instruct-Q4_K_M.gguf
outputs/gguf/hotel-agent-demo/hotel-agent-8B-DEMO-Q4_K_M.gguf
```

Sau khi đối chiếu `gguf_build_manifest.json`, SHA-256, smoke test và quyền dữ
liệu, tải riêng từng bản GGUF cùng model card:

```bash
python upload_gguf_hf.py --folder outputs/gguf/denglish
python upload_gguf_hf.py --folder outputs/gguf/denglish --confirm-upload --public
python upload_gguf_hf.py --folder outputs/gguf/hotel-agent-demo
python upload_gguf_hf.py --folder outputs/gguf/hotel-agent-demo --confirm-upload
```

Denglish GGUF vào `phgrouptechs/Denglish-8B-Instruct-GGUF`; hotel-agent demo
GGUF vào repo **riêng tư** `phgrouptechs/hotel-agent-demo-GGUF`. Script không
tải F16 hoặc `merged-hf/`; trên Hub chỉ có Q4, model card và manifest checksum.

### Tiếp tục trên pod RunPod đã build xong (14/12/2026)

Nếu đang dùng pod có thư mục `/workspace/denglish/outputs/gguf/hotel-agent-demo`,
**không train hoặc build lại**. Bản Q4 hiện đã vượt smoke test CPU; manifest
ghi SHA-256 `4f9101574b9667af95e92236f5cba1f83e81040b9647d9d199f083eafe1f33e1`.
Chạy trong terminal của **chính pod này**:

```bash
cd /workspace/denglish
git pull --ff-only
python -m pip install -r requirements.training.txt
python - <<'PY'
import hashlib, json
from pathlib import Path
folder = Path('outputs/gguf/hotel-agent-demo')
manifest = json.loads((folder / 'gguf_build_manifest.json').read_text())
artifact = folder / manifest['gguf_file']
assert manifest['project'] == 'hotel-agent' and manifest['demo_only'] is True
assert manifest['cpu_smoke_test'] == 'passed' and artifact.is_file()
digest = hashlib.file_digest(artifact.open('rb'), 'sha256').hexdigest()
assert digest == manifest['sha256'], 'GGUF không khớp SHA-256'
print('GGUF sẵn sàng:', artifact.name, digest)
PY
python upload_gguf_hf.py --folder outputs/gguf/hotel-agent-demo
```

Lệnh cuối ở trên là **dry run**. Uploader hiện đọc biến môi trường `HF_TOKEN`;
`hf auth login` một mình **không** cấp token cho script. Trên Hugging Face,
tạo token có quyền ghi model trong namespace `phgrouptechs` **và quyền tạo repo**
`phgrouptechs/hotel-agent-demo-GGUF` nếu repo chưa tồn tại. Không dùng token
chỉ có quyền `READ`. Nhập token tại prompt ẩn trong terminal; đừng chép token
vào lệnh, file, ảnh chụp màn hình hoặc chat:

```bash
read -r -s -p 'HF write token: ' HF_TOKEN; printf '\n'; export HF_TOKEN
python - <<'PY'
import os
from huggingface_hub import HfApi
print('Hugging Face account:', HfApi(token=os.environ['HF_TOKEN']).whoami()['name'])
PY
python upload_gguf_hf.py --folder outputs/gguf/hotel-agent-demo --confirm-upload
```

Upload có thể mất nhiều phút vì file Q4 gần 5 GB. Nếu kết nối ngắt sau khi
upload file nhưng trước model card hoặc manifest, chạy lại **cùng lệnh**; script
kiểm tra SHA-256 cục bộ và gửi lại các thành phần. Không tải F16 15 GB.
Xác nhận repo **private** có đủ file và checksum LFS trùng manifest:

```bash
python - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import HfApi
manifest = json.loads(Path('outputs/gguf/hotel-agent-demo/gguf_build_manifest.json').read_text())
repo = HfApi(token=os.environ['HF_TOKEN']).model_info(
    'phgrouptechs/hotel-agent-demo-GGUF', files_metadata=True)
files = {item.rfilename: item for item in repo.siblings}
required = {manifest['gguf_file'], 'README.md', 'gguf_build_manifest.json'}
assert repo.private and required <= files.keys(), 'Repo thiếu file hoặc không private'
lfs = files[manifest['gguf_file']].lfs
remote_sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
if remote_sha:
    assert remote_sha == manifest['sha256'], 'Checksum trên Hub không khớp'
    print('Đã xác minh GGUF private và checksum trên Hugging Face')
else:
    print('Đã xác minh repo private và đủ file; Hub không trả checksum, cần kiểm tra thủ công')
PY
unset HF_TOKEN
```

Sau khi thấy thông báo xác minh, vào RunPod **Stop pod** để ngừng tiền thuê GPU;
chỉ tắt tab terminal không dừng tính phí. Nếu chưa có token ghi, dừng pod trước
khi chờ xử lý quyền truy cập; giữ volume `/workspace` để tiếp tục từ GGUF đã build.
Khi khởi động lại pod, kiểm tra `test -f outputs/gguf/hotel-agent-demo/gguf_build_manifest.json`
trước khi chạy upload, vì pod mới không tự có volume của pod cũ.

Mỗi thư mục còn có `merged-hf/`, file F16 trung gian và
`gguf_build_manifest.json` (base, kiểu lượng tử, SHA-256, kết quả smoke test).
Chuẩn bị nhiều chục GB dung lượng trống cho **mỗi** model trong lúc build và
đủ RAM hoặc VRAM để ghép model 8B. Nếu train lại, dùng `--output-root` mới;
script không ghi đè output cũ.

Ví dụ chạy GGUF trên máy chỉ có CPU:

```bash
../llama.cpp/build/bin/llama-cli -m outputs/gguf/denglish/Denglish-8B-Instruct-Q4_K_M.gguf -p "Giải thích câu: She go yesterday" -st -n 128 -ngl 0 -t 4
../llama.cpp/build/bin/llama-cli -m outputs/gguf/hotel-agent-demo/hotel-agent-8B-DEMO-Q4_K_M.gguf -p "Tôi cần phòng cho hai người" -st -n 128 -ngl 0 -t 4
```

GGUF chỉ chạy **LLM văn bản** trên CPU; OCR, nhận dạng giọng nói, tạo giọng và
tool tra giá/phòng/đặt phòng vẫn là các thành phần riêng. Khi phân phối GGUF,
rà giấy phép của base model: Denglish dùng
[Llama 3](https://huggingface.co/unsloth/llama-3-8b-Instruct), hotel-agent dùng
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), và giữ phần thông báo bản
quyền cần thiết. Build GGUF không tự thay đổi model đang chạy production.

## 5. Model chấm phát âm riêng

### 5.1. Nếu có audio người học và điểm chấm thật

Mỗi file WAV/FLAC dài 0,5–20 giây, mono/stereo, 8–48 kHz. Tạo `labels.jsonl`
cùng thư mục với các file audio:

```json
{"audio":"audio/speaker01_001.wav","reference_text":"Where is the hotel?","language":"en","score":82,"score_source":"human","rater_id":"rater01","speaker_id":"speaker01","split":"train","consent_to_train":true}
```

Điểm là 0–100 do người nghe **âm thanh gốc** chấm. Đặt mỗi `speaker_id` vào
duy nhất một split. Cần ít nhất 100 train, 20 eval; ít nhất 3 người nói train,
2 người nói eval; mỗi ngôn ngữ định train có tối thiểu 20/5 mẫu train/eval.
Mặc định script yêu cầu cả `en` và `de`.

```bash
python train_pronunciation.py --manifest /data/pronunciation/labels.jsonl --validate-only
python train_pronunciation.py --manifest /data/pronunciation/labels.jsonl
python predict_pronunciation.py --audio /data/pronunciation/check.wav --reference "Where is the hotel?" --language en
python upload_pronunciation_hf.py                    # dry run
python upload_pronunciation_hf.py --confirm-upload
```

Model dùng encoder `facebook/wav2vec2-xls-r-300m`, học từ âm thanh và câu mẫu.
Nó chỉ trả **điểm tổng thể**, chưa phân tích lỗi từng âm vị. Train lưu kết quả
tốt nhất theo MAE trên người nói chưa thấy, và dừng nếu không tốt hơn baseline
trả điểm trung bình train. Bundle nằm ở `outputs/pronunciation` và uploader để
repo Hugging Face ở chế độ private theo mặc định.

Khi train lại, chọn thư mục output mới bằng `--output` vì script bảo vệ bundle
đã tồn tại. Dùng cùng đường dẫn đó với `predict_pronunciation.py --bundle` và
`upload_pronunciation_hf.py --folder`.

### 5.2. Nếu chưa có audio hoặc nhãn

Có thể khởi tạo **model tiếng Anh thử nghiệm** từ
[Speechocean762/OpenSLR SLR101](https://www.openslr.org/101/): 5.000 câu do
người học tiếng Anh đọc, có điểm của năm chuyên gia, giấy phép CC BY 4.0. Tải
và giải nén bộ dữ liệu chính thức, rồi chạy:

```bash
python prepare_speechocean762.py --source /data/speechocean762
python train_pronunciation.py --manifest pronunciation_data/speechocean762/labels.jsonl --languages en --validate-only
python train_pronunciation.py --manifest pronunciation_data/speechocean762/labels.jsonl --languages en
python upload_pronunciation_hf.py                    # dry run
```

Converter giữ split theo người nói của bộ gốc, chuyển điểm `total` từ 0–10
sang 0–100, và thêm nguồn CC BY 4.0 vào model card. Audio gốc không được upload
cùng model. Người nói trong tập này có tiếng mẹ đẻ là tiếng Trung; **không coi
độ chính xác trên tập này là bằng chứng model phù hợp người Việt**. Trước khi
hiển thị điểm cho học viên Việt Nam hoặc chấm tiếng Đức, cần thu âm có đồng ý
sử dụng, chấm tay và kiểm tra trên một tập người nói độc lập tương ứng.

## 6. Kiểm tra trước khi phát hành

- Xem `training_manifest.json` trong thư mục output; xác nhận base model,
  kích thước tập train/eval và điểm MAE (với model phát âm).
- Chạy thử các ca thật ngoài tập train. Với tutor, kiểm tra ảnh/OCR không sinh
  câu “máy nghe nhầm”. Với hotel agent, kiểm tra không bịa giá hoặc xác nhận
  thanh toán. Với phát âm, so điểm model với người chấm trên người nói chưa gặp.
- `upload_hf.py` và `upload_pronunciation_hf.py` đều dry run khi thiếu
  `--confirm-upload`. Cờ `--public` chỉ dùng sau khi rà quyền dữ liệu và model
  card. Upload model **không** tự triển khai endpoint production.
- Nếu script báo thiếu CUDA, thiếu số mẫu, tách người nói bị trùng, hoặc MAE
  không hơn baseline, sửa dữ liệu/môi trường rồi train lại; không bỏ các chặn
  này để tạo một model trông như đã được xác minh.
