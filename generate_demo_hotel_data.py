"""Generate synthetic hotel conversations for an isolated DEMO/SANDBOX train.

No customer messages, prices, availability, payments, or booking outcomes are
used. Never present this dataset or its adapter as a production model.
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHANNELS = ("facebook", "zalo", "telegram")
ROOMS = ("phòng đôi", "phòng đơn", "phòng gia đình", "phòng hai giường")


def tool_call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": name, "arguments": arguments}}
    ]}


def build_rows():
    rows = []
    for index in range(12):
        checkin = date(2027, 1, 5) + timedelta(days=index * 3)
        checkout = checkin + timedelta(days=1 + index % 3)
        start, end = checkin.isoformat(), checkout.isoformat()
        room = ROOMS[index % len(ROOMS)]
        guests = 1 + index % 4
        code = f"SANDBOX-{index + 1:03d}"
        scenarios = [
            ([{"role": "user", "content": f"Tôi muốn đặt {room}, nhận phòng {start}."},
              {"role": "assistant", "content": "Dạ em đã ghi nhận ngày nhận phòng. Anh/chị dự định trả phòng ngày nào ạ?"}]),
            ([{"role": "user", "content": f"Nhóm {guests} người cần chỗ ở."},
              {"role": "assistant", "content": "Anh/chị muốn nhận phòng ngày nào để em kiểm tra ạ?"}]),
            ([{"role": "user", "content": f"Kiểm tra phòng từ {start} đến {end} giúp tôi."},
              tool_call("_fetch_available_rooms", {"checkin_date": start, "checkout_date": end})]),
            ([{"role": "user", "content": f"Còn {room} từ {start} đến {end} không?"},
              tool_call("_fetch_available_rooms", {"checkin_date": start, "checkout_date": end,
                                                   "room_type": room})]),
            ([{"role": "user", "content": f"{room.capitalize()} ngày {start} giá bao nhiêu?"},
              {"role": "assistant", "content": "Anh/chị dự định trả phòng ngày nào để em kiểm tra giá hiện tại ạ?"}]),
            ([{"role": "user", "content": f"Báo giá {room} từ {start} đến {end}."},
              tool_call("_fetch_available_rooms", {"checkin_date": start, "checkout_date": end,
                                                   "room_type": room})]),
            ([{"role": "user", "content": "Tôi muốn chuyển cọc ngay, gửi số tài khoản nhé."},
              {"role": "assistant", "content": "Em cần kiểm tra phòng và thông tin đặt phòng trước. Em chưa thể xác nhận cọc hoặc giữ phòng khi chưa có kết quả từ hệ thống ạ."}]),
            ([{"role": "user", "content": f"Kiểm tra mã thanh toán {code} giúp tôi."},
              tool_call("checkBookingDepositPaymentStatus", {"paymentCode": code})]),
            ([{"role": "user", "content": "Tôi chuyển khoản rồi, đã nhận được cọc chưa?"},
              {"role": "assistant", "content": "Anh/chị gửi mã thanh toán để em kiểm tra trạng thái trên hệ thống nhé. Em chưa có kết quả xác minh cọc lúc này."}]),
            ([{"role": "user", "content": "Tôi muốn biết quy định đổi hoặc hủy phòng."},
              {"role": "assistant", "content": "Em sẽ chuyển nhân viên kiểm tra chính sách đang áp dụng cho đơn của anh/chị; em chưa có dữ liệu chính sách đã xác minh để khẳng định điều kiện cụ thể."}]),
            ([{"role": "user", "modality": "image_ocr", "ocr_verified": True,
               "content": f"Ảnh chụp có dòng '{room}', phần ngày và giá không đọc rõ."},
              {"role": "assistant", "content": "Em chỉ đọc được loại phòng từ phần chữ trích xuất; ngày và giá chưa rõ. Anh/chị cho em biết ngày nhận phòng để kiểm tra thông tin hiện tại ạ?"}]),
            ([{"role": "user", "modality": "audio_transcript", "audio_verified": True,
               "content": f"Cho tôi {room} nhận ngày {start}."},
              {"role": "assistant", "content": "Em đã ghi nhận ngày nhận phòng và loại phòng. Anh/chị dự định ở đến ngày nào ạ?"}]),
            ([{"role": "user", "content": "Tôi không hài lòng vì chưa được phản hồi về đơn đặt phòng."},
              {"role": "assistant", "content": "Em xin lỗi vì sự chậm trễ. Anh/chị cho em mã đặt phòng để chuyển nhân viên kiểm tra và phản hồi chính xác ạ?"}]),
            ([{"role": "user", "content": f"Chúng tôi đi {guests} người."},
              {"role": "user", "content": f"Nhận phòng {start}, thích {room}."},
              {"role": "assistant", "content": "Em đã ghi nhận số khách, ngày nhận và loại phòng. Anh/chị dự định trả phòng ngày nào ạ?"}]),
            ([{"role": "user", "content": "Tôi muốn hủy đơn đã đặt."},
              {"role": "assistant", "content": "Anh/chị gửi mã đặt phòng để nhân viên kiểm tra điều kiện hủy và trạng thái đơn trước khi xử lý ạ."}]),
            ([{"role": "user", "content": f"Kiểm tra {room} từ {start} đến {end}, ưu tiên tầng thấp."},
              tool_call("_fetch_available_rooms", {"checkin_date": start, "checkout_date": end,
                                                   "room_type": room, "floor": "tầng thấp"})]),
        ]
        for scenario_index, messages in enumerate(scenarios):
            rows.append({
                "synthetic_demo": True,
                "approved_for_training": True,
                "anonymized_for_training": True,
                "verified_booking_outcome": False,
                "channel": CHANNELS[(index + scenario_index) % len(CHANNELS)],
                "conversation_id": f"sandbox-{scenario_index:02d}-{index:02d}",
                "messages": messages,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "processed_dataset" / "hotel-demo.jsonl")
    args = parser.parse_args()
    rows = build_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"DEMO/SANDBOX: wrote {len(rows)} synthetic conversations to {args.output}")


if __name__ == "__main__":
    main()
