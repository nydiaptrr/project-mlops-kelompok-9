from typing import Literal

from pydantic import BaseModel, Field, model_validator

Bulan = Literal[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


class PredictionInput(BaseModel):
    """Input satu reservasi hotel untuk endpoint /predict."""

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=1000)
    arrival_date_month: Bulan
    arrival_date_week_number: int = Field(ge=1, le=53)
    arrival_date_day_of_month: int = Field(ge=1, le=31)
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=100)
    adults: int = Field(ge=0, le=60)
    children: float = Field(default=0, ge=0, le=20)
    babies: int = Field(default=0, ge=0, le=20)
    meal: Literal["BB", "HB", "FB", "SC", "Undefined"]
    market_segment: Literal[
        "Online TA", "Offline TA/TO", "Direct", "Corporate",
        "Groups", "Complementary", "Aviation", "Undefined",
    ]
    distribution_channel: Literal[
        "TA/TO", "Direct", "Corporate", "GDS", "Undefined",
    ]
    is_repeated_guest: Literal[0, 1] = 0
    previous_cancellations: int = Field(default=0, ge=0, le=100)
    previous_bookings_not_canceled: int = Field(default=0, ge=0, le=200)
    reserved_room_type: Literal["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    agent: float = Field(default=0, ge=0, le=1000)
    company: float = Field(default=0, ge=0, le=1000)
    customer_type: Literal["Contract", "Group", "Transient", "Transient-Party"]
    adr: float = Field(ge=0, le=5000)
    total_of_special_requests: int = Field(default=0, ge=0, le=10)

    @model_validator(mode="after")
    def minimal_satu_tamu(self):
        if self.adults + self.children + self.babies < 1:
            raise ValueError("Jumlah tamu (adults + children + babies) minimal 1.")
        return self