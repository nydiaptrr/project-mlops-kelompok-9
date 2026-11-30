from pydantic import BaseModel


class PredictionInput(BaseModel):
    lead_time: int
    adults: int
    children: float = 0
    babies: int = 0
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    booking_changes: int = 0
    previous_cancellations: int = 0
    previous_bookings_not_canceled: int = 0
    days_in_waiting_list: int = 0
    adr: float
    required_car_parking_spaces: int = 0
    total_of_special_requests: int = 0
