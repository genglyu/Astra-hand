"""Read-only display bound for 480 ms revolutions. NumPy is not required."""

# A quarter of the nominal rotation, including camera lag and the forecast.
MAX_SPAN_MS = 120


def short_view(packet):
    """Only forecasts within 120 ms of the most recent direct exposure.

    The input is a Monitor.update result. Returning a new mapping deliberately
    leaves the actor, property memory and existing stopping evidence alone.
    """
    age = packet["age_ms"]
    if age is None or age < 20:
        return {}
    return {
        lead: pose
        for lead, pose in packet["forecasts"].items()
        if lead in (20, 40, 80) and age + lead <= MAX_SPAN_MS
    }
