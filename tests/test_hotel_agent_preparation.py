import json
import unittest

from data_preparation1 import normalize


BASE = {
    "approved_for_training": True,
    "anonymized_for_training": True,
    "channel": "zalo",
    "conversation_id": "reviewed-001",
    "messages": [
        {"role": "user", "content": "Còn phòng cho hai người không?"},
        {"role": "assistant", "content": "Anh/chị dự định nhận phòng ngày nào ạ?"},
    ],
}


class HotelAgentPreparationTests(unittest.TestCase):
    def test_legacy_text_and_tools_schema(self):
        _, item = normalize(BASE, 1)
        self.assertEqual(item["completion"][0]["role"], "assistant")
        self.assertIn("_fetch_available_rooms", {t["function"]["name"] for t in item["tools"]})

    def test_ocr_and_audio_require_reviewed_transcripts(self):
        for modality, flag in (("image_ocr", "ocr_verified"), ("audio_transcript", "audio_verified")):
            row = {**BASE, "messages": [
                {"role": "user", "modality": modality, "content": "Tôi muốn đặt phòng ngày 15.", flag: True},
                {"role": "assistant", "content": "Anh/chị dự định trả phòng ngày nào ạ?"},
            ]}
            _, item = normalize(row, 1)
            self.assertIn("đã kiểm tra", item["prompt"][1]["content"])
            row["messages"][0][flag] = False
            with self.assertRaises(ValueError):
                normalize(row, 1)

    def test_tool_call_is_trainable_completion(self):
        row = {**BASE, "messages": [
            {"role": "user", "content": "Kiểm tra phòng 15-16/12 giúp tôi"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "_fetch_available_rooms",
                "arguments": {"checkin_date": "2026-12-15", "checkout_date": "2026-12-16"},
            }}]},
        ]}
        _, item = normalize(row, 1)
        self.assertEqual(item["completion"][0]["tool_calls"][0]["function"]["name"], "_fetch_available_rooms")

    def test_booking_confirmation_requires_verified_tool_results(self):
        payment_call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "checkBookingDepositPaymentStatus", "arguments": {"paymentCode": "DEMO"},
        }}]}
        booking_call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "createRoomBooking", "arguments": {
                "roomId": "room-1", "guestInfo": {"name": "[GUEST]", "phone": "[PHONE]"},
                "checkInDate": "2026-12-15", "checkOutDate": "2026-12-16",
                "advancePayment": 100000, "advancePaymentMethod": "bank_transfer",
            },
        }}]}
        messages = [
            {"role": "user", "content": "Tôi đã chuyển khoản cọc"},
            payment_call,
            {"role": "tool", "name": "checkBookingDepositPaymentStatus", "content": {"status": "completed"}},
            booking_call,
            {"role": "tool", "name": "createRoomBooking", "content": {"success": True, "bookingId": "booking-1"}},
            {"role": "assistant", "content": "Đặt phòng thành công, em sẽ gửi chi tiết."},
        ]
        row = {**BASE, "messages": messages, "verified_tool_results": True,
               "verified_booking_outcome": True, "reply_mode": "voice"}
        _, item = normalize(row, 1)
        self.assertIn("TTS", item["prompt"][0]["content"])
        self.assertEqual(item["prompt"][-1]["name"], "createRoomBooking")
        with self.assertRaises(ValueError):
            normalize({**row, "verified_tool_results": False}, 1)
        with self.assertRaises(ValueError):
            normalize({**row, "messages": messages[:3] + messages[-1:]}, 1)

    def test_tool_result_redacts_secrets(self):
        row = {**BASE, "verified_tool_results": True, "messages": [
            {"role": "user", "content": "Kiểm tra phòng"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "_fetch_available_rooms", "arguments": {"checkin_date": "2026-12-15", "checkout_date": "2026-12-16"},
            }}]},
            {"role": "tool", "name": "_fetch_available_rooms", "content": {"status": "ok", "access_token": "private-token"}},
            {"role": "assistant", "content": "Anh/chị cho em biết số khách ạ."},
        ]}
        _, item = normalize(row, 1)
        self.assertEqual(json.loads(item["prompt"][-1]["content"])["access_token"], "[REDACTED]")


if __name__ == "__main__":
    unittest.main()
