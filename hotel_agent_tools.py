"""Tool schemas mirrored from PHGroup-AI/chat_engine.py for hotel-agent SFT.

The model may request these functions; the authenticated runtime executes them.
OCR and speech recognition happen before the text model; TTS happens afterward.
"""

HOTEL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "_fetch_available_rooms",
            "description": "Kiểm tra phòng trống và giá hiện tại cho khách sạn và ngày ở; không tự đoán.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hotelId": {"type": "string"},
                    "checkin_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "checkout_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "room_type": {"type": "string"},
                    "floor": {"type": "string"},
                },
                "required": ["checkin_date", "checkout_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "createBookingDepositPayment",
            "description": "Tạo mã cọc sau khi đã kiểm tra phòng và khách xác nhận muốn giữ phòng.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hotelId": {"type": "string"},
                    "roomId": {"type": "string"},
                    "amount": {"type": "number"},
                    "guestName": {"type": "string"},
                    "guestPhone": {"type": "string"},
                    "checkInDate": {"type": "string"},
                    "checkOutDate": {"type": "string"},
                },
                "required": ["roomId", "amount", "guestName", "guestPhone", "checkInDate", "checkOutDate"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checkBookingDepositPaymentStatus",
            "description": "Đọc trạng thái cọc từ backend bằng mã thanh toán hoặc ID lịch sử.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paymentCode": {"type": "string"},
                    "paymentHistoryId": {"type": "string"},
                    "hotelId": {"type": "string"},
                    "roomId": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "createRoomBooking",
            "description": "Tạo booking sau khi backend xác nhận cọc hoàn tất và khách đồng ý.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hotelId": {"type": "string"},
                    "roomId": {"type": "string"},
                    "guestInfo": {"type": "object"},
                    "checkInDate": {"type": "string"},
                    "checkOutDate": {"type": "string"},
                    "advancePayment": {"type": "number"},
                    "advancePaymentMethod": {"type": "string"},
                },
                "required": ["roomId", "guestInfo", "checkInDate", "checkOutDate", "advancePayment", "advancePaymentMethod"],
            },
        },
    },
]

TOOL_NAMES = {tool["function"]["name"] for tool in HOTEL_TOOLS}
