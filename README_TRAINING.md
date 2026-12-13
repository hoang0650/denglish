# Huấn luyện các model Denglish và PHHotel

Tài liệu này hướng dẫn **ba pipeline riêng** trong repo `denglish`. Chạy lệnh từ
thư mục gốc của repo trên máy có CUDA GPU (ví dụ RunPod). Các lệnh upload mặc
định chỉ kiểm tra; không tự đăng model khi train xong.

| Model | Việc được học | Script dữ liệu | Script train | Đích Hugging Face |
| --- | --- | --- | --- | --- |
| Denglish tutor | Sửa bài đọc/viết, giải thích tiếng Anh/Đức từ text, OCR hoặc bản chép lời | `data_preparation.py` | `train.py --project denglish` | `phgrouptechs/Denglish-8B-Instruct` |
| Hotel agent | Tư vấn trên Fanpage/Zalo OA/Telegram từ hội thoại đã duyệt | `data_preparation1.py` | `train.py --project hotel-agent` | `phgrouptechs/hotel-agent` |
| Pronunciation assessor | Chấm điểm tổng thể từ **âm thanh gốc + câu mẫu** | `pronunciation_data.py` / `prepare_speechocean762.py` | `train_pronunciation.py` | `phgrouptechs/denglish-pronunciation` |

## 1. Chuẩn bị môi trường

1. Dùng Python 3.10+ trong virtual environment trên máy Linux có GPU. Cài bản
   PyTorch và torchaudio tương thích driver/CUDA theo
   [hướng dẫn chính thức của PyTorch](https://pytorch.org/get-started/locally/).
2. Trong thư mục repo, cài các gói còn lại và kiểm tra GPU:

   ```bash
   python -m pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
   ```

3. Đặt `HF_TOKEN` bằng secret của RunPod hoặc biến môi trường trước khi upload;
   không ghi token vào code, JSONL, README hoặc Git. Tài khoản có quyền ghi vào
   namespace `phgrouptechs`.

`outputs/`, `processed_dataset/` và `pronunciation_data/` được Git bỏ qua. Giữ
audio, hội thoại và dữ liệu cá nhân ngoài repo/commit. GPU, dung lượng và thời
gian thực tế phụ thuộc model, độ dài mẫu và batch size; nên thử trên tập nhỏ
đã được duyệt trước.

Nếu repo Hugging Face đích đã công khai, script upload sẽ yêu cầu thêm
`--public` sau khi bạn rà lại quyền dữ liệu; mặc định không tự đổi trạng thái
riêng tư/công khai của repo đã tồn tại.

## 2. Denglish tutor: đọc, viết, giải thích bài

`data_preparation.py` lấy các dòng phù hợp trong `vn_mix_data.json`, loại dữ
liệu STT/grammar/vocabulary tổng hợp chất lượng kém, bỏ trùng và tách train/eval.
Có thể bổ sung file JSONL đã được người phụ trách rà soát. Ví dụ một dòng:

```json
{"instruction":"Sửa câu tiếng Anh sau và giải thích bằng tiếng Việt","input":"She go to school yesterday.","output":"She went to school yesterday. Vì mốc thời gian là yesterday, dùng quá khứ đơn went.","modality":"text","approved_for_training":true}
```

`modality` nhận `text`, `image_ocr` hoặc `audio_transcript`. Với `image_ocr`,
`input` phải là **chữ OCR đã kiểm tra**, không phải đường dẫn ảnh. Với
`audio_transcript`, cần thêm `"audio_verified":true`; chỉ sửa nội dung/ngữ
pháp, không suy ra điểm phát âm từ transcript.

```bash
python data_preparation.py
# Hoặc thêm dữ liệu đã duyệt:
python data_preparation.py --approved-jsonl /data/reviewed_tutor.jsonl
python train.py --project denglish
python upload_hf.py --project denglish                 # dry run
python upload_hf.py --project denglish --confirm-upload
```

Adapter được lưu ở `outputs/denglish`. Base model mặc định trong `train.py` là
`unsloth/llama-3-8b-Instruct-bnb-4bit`. Trước khi train, code yêu cầu tối thiểu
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

`channel` nhận `facebook`, `zalo`, `telegram`. Không ghi xác nhận cọc/giữ phòng
thành công nếu chưa có kết quả đã kiểm chứng; script sẽ từ chối câu xác nhận
khi `verified_booking_outcome` không phải `true`. Script ẩn email, điện thoại
và một số mã số phổ biến, nhưng vẫn phải rà soát ẩn danh thủ công trước khi
train. Không đưa token, mật khẩu hoặc tin nhắn riêng tư chưa được phép vào tập.

```bash
python data_preparation1.py --approved-jsonl /data/reviewed_hotel.jsonl
python train.py --project hotel-agent
python upload_hf.py --project hotel-agent              # dry run
python upload_hf.py --project hotel-agent --confirm-upload
```

Adapter ở `outputs/hotel-agent`, base mặc định `Qwen/Qwen3-8B`. Cần ít nhất
100 mẫu train và 10 mẫu eval sau khi tách theo cuộc trò chuyện. Hotel agent chỉ
được xác nhận giá, phòng trống, trạng thái cọc và booking sau khi công cụ thật
trả kết quả; fine-tune không thay thế các tool gọi API đó.

## 4. Model chấm phát âm riêng

### 4.1. Nếu có audio người học và điểm chấm thật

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

### 4.2. Nếu chưa có audio hoặc nhãn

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

## 5. Kiểm tra trước khi phát hành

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
