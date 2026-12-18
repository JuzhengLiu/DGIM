"""One epoch schedule for the data loader, trainer and metrics exporter."""

D13_STUDIES = tuple(f"{prefix}{i:02d}" for prefix in ("N", "S") for i in range(1, 9))
V33_STUDIES = ("T1", "T2", "T3", "T4")
V34_ABLATIONS = ("W01", "W02")
LOCAL_GEOMETRY = ("M01", "D13", *D13_STUDIES, *V33_STUDIES, *V34_ABLATIONS)
P20_TEACHERS = ("D13", "D14", "D15", "D16", *D13_STUDIES, *V33_STUDIES, *V34_ABLATIONS)
P20_STUDIES = tuple(f"M{i:02d}" for i in range(1, 13)) + P20_TEACHERS
FINE_TEACHERS = ("L6", "L7", "L8", *P20_TEACHERS)


def fine_teacher_strength(settings, epoch):
    """Zero-based epoch. Students can continue after the last teacher weight."""
    if settings.get("MODE") not in FINE_TEACHERS:
        return 0.0
    schedule = settings["TEACHER_SCHEDULE"]
    return float(schedule[epoch]) if 0 <= epoch < len(schedule) else 0.0
