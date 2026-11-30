
from pydantic import BaseModel


class PredictionInput(BaseModel):
    hotel: str
    lead_time: int
    arrival_date_month: str
    arrival_date_week_number: int
    arrival_date_day_of_month: int
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    adults: int
    children: float = 0
    babies: int = 0
    meal: str
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int = 0
    previous_cancellations: int = 0
    previous_bookings_not_canceled: int = 0
    reserved_room_type: str
    deposit_type: str
    agent: float = 0
    company: float = 0
    customer_type: str
    adr: float
    total_of_special_requests: int = 0
