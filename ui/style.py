"""
Shared visual style constants for the whole GUI.

Kept in its own module (rather than in `gui.py`) so that files under `ui/`
can import it without creating a circular import with `gui.py` (which itself
imports from `ui/`).
"""

ACCENT = "#3E7A4B"          # deep leaf green
ACCENT_HOVER = "#2F5E3A"
ACCENT_SOFT = ("#E4EFE6", "#25342A")   # faint accent wash — hover states, subtle fills
CARD_FG = ("gray93", "gray17")
CARD_BORDER = ("gray80", "gray28")
DANGER = "firebrick3"
DANGER_HOVER = "firebrick4"
STATUS_IDLE = ("gray60", "gray50")
STATUS_OK = "#3E7A4B"
STATUS_ERROR = "#B4432F"
RADIUS_CARD = 14
RADIUS_BTN = 8

# CustomTkinter's built-in "green" theme (`ctk.set_default_color_theme("green")`)
# uses a brighter mint green (#2CC985) than ACCENT for any widget that doesn't
# override its colors explicitly — mixing the two reads as a mistake, not a
# choice. Every colored widget in this app should go through one of the
# kwargs helpers below (or otherwise set fg_color=ACCENT explicitly) rather
# than falling back on the theme default.


def card_kwargs():
    """Common kwargs for a "card" style CTkFrame (section container)."""
    return dict(fg_color=CARD_FG, corner_radius=RADIUS_CARD, border_width=1, border_color=CARD_BORDER)


def primary_button_kwargs():
    """Solid-fill accent button — for the one main action in a given view
    (Uruchom analizę, Zapisz, Zapisz konfigurację). Used sparingly on purpose:
    if everything is a primary button, nothing reads as primary."""
    return dict(fg_color=ACCENT, hover_color=ACCENT_HOVER, corner_radius=RADIUS_BTN,
                text_color="white")


def ghost_button_kwargs():
    """Outline-style button — for secondary actions (Wybierz..., Otwórz,
    Anuluj, toolbar buttons). Reads as clickable without competing with the
    primary action for attention."""
    return dict(fg_color="transparent", hover_color=ACCENT_SOFT, border_width=1,
                border_color=ACCENT, text_color=ACCENT, corner_radius=RADIUS_BTN)


def danger_button_kwargs():
    """Solid-fill red button — for destructive/stop actions (Zatrzymaj, Usuń pole)."""
    return dict(fg_color=DANGER, hover_color=DANGER_HOVER, corner_radius=RADIUS_BTN,
                text_color="white")


def switch_kwargs():
    """Common kwargs for a CTkSwitch/CTkCheckBox so its "on" color is ACCENT,
    not the theme's default mint green."""
    return dict(progress_color=ACCENT, fg_color=("gray70", "gray35"), button_hover_color=ACCENT_HOVER)


def checkbox_kwargs():
    return dict(fg_color=ACCENT, hover_color=ACCENT_HOVER, checkbox_width=18, checkbox_height=18)


def entry_kwargs():
    return dict(corner_radius=RADIUS_BTN, border_color=CARD_BORDER)