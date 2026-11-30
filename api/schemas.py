from pydantic import BaseModel


class PredictionInput(BaseModel):
    lead_time: int
    adults: int
    children: float = 0
    babies: int = 0
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    previous_cancellations: int = 0
    previous_bookings_not_canceled: int = 0
    adr: float
    total_of_special_requests: int = 0
