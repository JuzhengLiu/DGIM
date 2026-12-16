"""One epoch schedule for the data loader, trainer and metrics exporter."""

FINE_TEACHERS = ("L6", "L7", "L8")


def fine_teacher_strength(settings, epoch):
    """Zero-based epoch. Students can continue after the last teacher weight."""
    if settings.get("MODE") not in FINE_TEACHERS:
        return 0.0
    schedule = settings["TEACHER_SCHEDULE"]
    return float(schedule[epoch]) if 0 <= epoch < len(schedule) else 0.0
