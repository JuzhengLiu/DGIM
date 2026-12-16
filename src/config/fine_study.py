"""One epoch schedule for the data loader, trainer and metrics exporter."""

P20_TEACHERS = ("D13", "D14", "D15", "D16")
P20_STUDIES = tuple(f"M{i:02d}" for i in range(1, 13)) + P20_TEACHERS
FINE_TEACHERS = ("L6", "L7", "L8", *P20_TEACHERS)


def fine_teacher_strength(settings, epoch):
    """Zero-based epoch. Students can continue after the last teacher weight."""
    if settings.get("MODE") not in FINE_TEACHERS:
        return 0.0
    schedule = settings["TEACHER_SCHEDULE"]
    return float(schedule[epoch]) if 0 <= epoch < len(schedule) else 0.0
