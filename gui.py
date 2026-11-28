#!/usr/bin/env python3
"""
Plant Color Analysis - GUI application.

A CustomTkinter front-end for `PlantColorAnalyzer` (main.py) — the exact
same processing pipeline used by the CLI, so results never drift between
the two (see main.py's module docstring for why that matters).

Config is loaded from `config.yaml` into `self.full_config`. Only a curated
"safe" subset of it is exposed as bounded widgets here (sliders/dropdowns
that can't hold an invalid value, the visual chart-grid editor, the scale
calibration section, and the CSV column checklist — each maintaining its
own invariants); everything else (detection thresholds, ridge_alpha,
morphology) stays in the file, editable via the "Otwórz plik konfiguracji"
escape hatch. Widget edits only reach the file when the user clicks "Zapisz
konfigurację" — running an analysis never overwrites it.
"""
import copy
import threading
from pathlib import Path

import customtkinter as ctk
import cv2
import yaml

from main import PlantColorAnalyzer
from src.app_paths import get_user_config_path, is_frozen
from src.color_chart import ColorChartDetector
from src.exporter import AVAILABLE_CSV_COLUMNS, save_processing_log
from src.scale import ScaleCalibrator
from ui.chart_editor import ChartGridEditor
from ui.platform_utils import (
    open_path, ask_directory, ask_open_filename, ask_save_filename,
    show_info, show_warning, show_error, ask_yes_no, nudge_redraw,
)

SCALE_MODE_LABELS = {
    'auto': 'Automatyczna (z wykrytego wzorca)',
    'manual': 'Ręczna (stała wartość)',
}
SCALE_LABEL_TO_MODE = {label: mode for mode, label in SCALE_MODE_LABELS.items()}

# -- Shared visual style ---------------------------------------------------
# One small palette/radius set, reused everywhere, instead of every frame and
# button picking its own defaults. Keeps the "card" look (rounded, subtly
# bordered sections) and the accent color consistent across all four tabs.
# Lives in `ui/style.py` (not here) so `ui/*` files can import it too without
# a circular import back into this module.
from ui.style import (
    ACCENT, ACCENT_HOVER, CARD_BORDER, RADIUS_CARD, RADIUS_BTN,
    STATUS_IDLE, STATUS_OK, STATUS_ERROR,
    card_kwargs, primary_button_kwargs, ghost_button_kwargs, danger_button_kwargs,
    switch_kwargs, checkbox_kwargs, entry_kwargs,
)

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("green")


class PlantAnalysisGUI:
    """CustomTkinter GUI for Plant Color Analysis."""

    DEFAULT_CONFIG_PATH = "./config.yaml"

    def __init__(self, root: ctk.CTk):
        """Build the window and load the default config into it.

        Args:
            root: the CTk root window.
        """
        self.root = root
        self.root.title("Plant Color Analysis")
        self.root.geometry("1000x760")
        self.root.minsize(860, 640)

        self.processing = False
        self.full_config: dict = {}

        # A packaged app has no `./test_data`/`./output`/`./config.yaml` relative
        # to its (unpredictable) working directory — fall back to sensible,
        # always-writable defaults under the user's home folder instead.
        if is_frozen():
            default_config_path = str(get_user_config_path())
            default_input_folder = str(Path.home())
            default_output_folder = str(Path.home() / "PlantColorAnalysis_output")
        else:
            default_config_path = self.DEFAULT_CONFIG_PATH
            default_input_folder = "./test_data"
            default_output_folder = "./output"

        self.config_file = ctk.StringVar(value=default_config_path)
        self.input_folder = ctk.StringVar(value=default_input_folder)
        self.output_folder = ctk.StringVar(value=default_output_folder)
        self.debug_mode = ctk.BooleanVar(value=False)
        self.color_correction = ctk.BooleanVar(value=True)
        self.save_normalized = ctk.BooleanVar(value=True)
        self.plant_format = ctk.StringVar(value="png")
        self.min_area_text = ctk.StringVar(value="500")
        self.chart_size_cm_text = ctk.StringVar(value="10.0")
        self.manual_cm_per_pixel_text = ctk.StringVar(value="")
        self.csv_column_vars: dict = {}

        self._build_ui()
        self.load_config()
        self._center_window()

    def _center_window(self):
        """Center the window on screen."""
        self.root.update_idletasks()
        width, height = self.root.winfo_width(), self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self):
        """Build the whole window: header, tabs, and the bottom run/status bar."""
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        self._build_header()

        # `command=` fires on every tab switch — nudged for the same Tcl/Tk
        # macOS redraw bug `nudge_redraw` documents (switching tabs recomputes
        # the whole layout, which can trigger it just as a closed dialog does).
        self.tabview = ctk.CTkTabview(self.root, corner_radius=RADIUS_CARD,
                                       segmented_button_selected_color=ACCENT,
                                       segmented_button_selected_hover_color=ACCENT_HOVER,
                                       command=lambda: nudge_redraw(self.root))
        self.tabview.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 8))
        self._build_basic_tab(self.tabview.add("Podstawowe"))
        self._build_chart_tab(self.tabview.add("Wzorzec kolorów"))
        self._build_config_tab(self.tabview.add("Konfiguracja"))
        self._build_results_tab(self.tabview.add("Wyniki"))

        self._build_footer()

    def _build_header(self):
        """Title bar."""
        header = ctk.CTkFrame(self.root, **card_kwargs())
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))

        inner = ctk.CTkFrame(header, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)

        ctk.CTkLabel(inner, text="🌱 Plant Color Analysis",
                     font=ctk.CTkFont(size=24, weight="bold"), text_color=ACCENT).pack(anchor="w")
        ctk.CTkLabel(inner, text="Automatyczna normalizacja kolorów i segmentacja roślin",
                     font=ctk.CTkFont(size=13), text_color=("gray30", "gray70")).pack(anchor="w", pady=(2, 0))

    def _build_footer(self):
        """Progress bar, status label, and run/stop/help buttons."""
        outer = ctk.CTkFrame(self.root, **card_kwargs())
        outer.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 16))
        outer.grid_columnconfigure(0, weight=1)

        footer = ctk.CTkFrame(outer, fg_color="transparent")
        footer.grid(row=0, column=0, sticky="ew", padx=18, pady=14)
        footer.grid_columnconfigure(0, weight=1)

        self.progress_bar = ctk.CTkProgressBar(footer, height=14, corner_radius=7, progress_color=ACCENT)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 10))

        status_row = ctk.CTkFrame(footer, fg_color="transparent")
        status_row.grid(row=1, column=0, sticky="w")
        self.status_dot = ctk.CTkLabel(status_row, text="●", text_color=STATUS_IDLE,
                                        font=ctk.CTkFont(size=13), width=14)
        self.status_dot.pack(side="left")
        self.status_label = ctk.CTkLabel(status_row, text="Gotowy do pracy", font=ctk.CTkFont(size=13))
        self.status_label.pack(side="left")

        button_row = ctk.CTkFrame(footer, fg_color="transparent")
        button_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))

        self.run_button = ctk.CTkButton(button_row, text="▶  Uruchom analizę", command=self.run_analysis,
                                          height=38, font=ctk.CTkFont(size=13, weight="bold"),
                                          **primary_button_kwargs())
        self.run_button.grid(row=0, column=0, padx=(0, 8))

        self.stop_button = ctk.CTkButton(button_row, text="⏹  Zatrzymaj", command=self.stop_analysis,
                                          state="disabled", height=38, **danger_button_kwargs())
        self.stop_button.grid(row=0, column=1, padx=8)

        ctk.CTkButton(button_row, text="❓  Pomoc", command=self.show_help, height=38,
                       **ghost_button_kwargs()).grid(row=0, column=2, padx=8)

    # -- Podstawowe tab --------------------------------------------------

    def _build_basic_tab(self, tab):
        """Input/output folders and the two run-time toggles that always mattered most."""
        tab.grid_columnconfigure(0, weight=1)

        # `_folder_row(..., row=N)` occupies grid rows 2N and 2N+1 (label + entry/buttons),
        # so the two calls below use rows 0-3; everything after must start at row 4.
        self._folder_row(tab, "📁 Folder ze zdjęciami:", self.input_folder,
                          self.browse_input, row=0)
        self._folder_row(tab, "💾 Folder wyników:", self.output_folder,
                          self.browse_output, row=1)

        options = ctk.CTkFrame(tab, **card_kwargs())
        options.grid(row=4, column=0, sticky="ew", pady=(8, 16))
        ctk.CTkSwitch(options, text="Korekcja kolorów (wykryj próbnik i normalizuj)",
                       variable=self.color_correction, onvalue=True, offvalue=False,
                       **switch_kwargs()).pack(anchor="w", padx=18, pady=(14, 6))
        ctk.CTkSwitch(options, text="Tryb debug (zapisz obrazy pośrednie)",
                       variable=self.debug_mode, onvalue=True, offvalue=False,
                       **switch_kwargs()).pack(anchor="w", padx=18, pady=(0, 14))

        info = ctk.CTkTextbox(tab, wrap="word", corner_radius=RADIUS_CARD,
                               border_width=1, border_color=CARD_BORDER, border_spacing=14)
        info.grid(row=5, column=0, sticky="nsew")
        tab.grid_rowconfigure(5, weight=1)
        info.insert("1.0", (
            "Program zawsze:\n"
            "  • wytnie roślinę z tła (automatyczna segmentacja)\n"
            "  • obliczy statystyki kolorów (RGB, LAB)\n"
            "  • obliczy powierzchnię rośliny w pikselach\n"
            "  • zapisze dane do CSV oraz obrazy PNG\n\n"
            "Opcjonalnie (z korekcją kolorów):\n"
            "  • wykryje próbnik kolorów na zdjęciach\n"
            "  • znormalizuje kolory całego zdjęcia\n\n"
            "Wymagania:\n"
            "  • zdjęcia w formacie JPG/JPEG lub PNG\n"
            "  • jednolite tło kontrastujące z rośliną\n"
            "  • (opcjonalnie) widoczny próbnik kolorów\n\n"
            "Wskazówka: włącz tryb debug, aby zobaczyć jak program\n"
            "segmentuje rośliny i (jeśli włączone) wykrywa próbnik."
        ))
        info.configure(state="disabled")

    def _folder_row(self, parent, label_text, variable, browse_command, row):
        """A labeled folder path row: entry + Wybierz/Otwórz buttons."""
        ctk.CTkLabel(parent, text=label_text, font=ctk.CTkFont(weight="bold")).grid(
            row=row * 2, column=0, sticky="w", pady=(4, 4))

        row_frame = ctk.CTkFrame(parent, fg_color="transparent")
        row_frame.grid(row=row * 2 + 1, column=0, sticky="ew", pady=(0, 12))
        row_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkEntry(row_frame, textvariable=variable, **entry_kwargs()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row_frame, text="Wybierz...", width=90, command=browse_command,
                       **ghost_button_kwargs()).grid(row=0, column=1, padx=4)
        ctk.CTkButton(row_frame, text="Otwórz", width=80,
                       command=lambda: self._open_folder(variable.get()),
                       **ghost_button_kwargs()).grid(row=0, column=2, padx=(4, 0))

    # -- Wzorzec kolorów tab ------------------------------------------------

    def _build_chart_tab(self, tab):
        """Visual editor for the color chart's grid layout and reference colors.

        Wrapped in a scrollable frame (matching the Konfiguracja tab) since the
        grid editor plus the scale-calibration section below it can be taller
        than the visible tab area on smaller screens, otherwise clipping the
        scale section with no way to reach it.
        """
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.grid_columnconfigure(0, weight=1)

        hint = ctk.CTkFrame(scroll, **card_kwargs())
        hint.grid(row=0, column=0, sticky="ew", pady=(4, 14))
        ctk.CTkLabel(hint, text=(
            "Kliknij pole, aby ustawić jego etykietę i kolor referencyjny zgodnie z "
            "fizycznym wzorcem kolorów użytym na Twoich zdjęciach. „★ biały punkt” "
            "oznacza pole używane do balansu bieli — może być tylko jedno."
        ), wraplength=740, justify="left").pack(anchor="w", padx=16, pady=12)

        self.chart_editor = ChartGridEditor(scroll, self.full_config.get('color_chart', {}), on_change=self.log)
        self.chart_editor.grid(row=1, column=0, sticky="nw")

        self._build_scale_section(scroll, row=2)

    def _build_scale_section(self, tab, row):
        """Physical scale calibration: chart size, auto/manual mode, and a
        "measure from a sample photo" helper for manual mode."""
        frame = ctk.CTkFrame(tab, **card_kwargs())
        frame.grid(row=row, column=0, sticky="ew", pady=(20, 0))
        frame.grid_columnconfigure(2, weight=1)

        ctk.CTkLabel(frame, text="Skala fizyczna (przeliczanie px → cm)",
                     font=ctk.CTkFont(size=14, weight="bold"), text_color=ACCENT).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(16, 10))

        ctk.CTkLabel(frame, text="Rozmiar wzorca (bok kwadratu, cm)").grid(
            row=1, column=0, sticky="w", padx=14, pady=4)
        size_entry = ctk.CTkEntry(frame, textvariable=self.chart_size_cm_text, width=90, justify="right",
                                   **entry_kwargs())
        size_entry.grid(row=1, column=1, sticky="w", padx=(8, 14), pady=4)
        size_entry.bind("<FocusOut>", self._on_chart_size_focusout)

        ctk.CTkLabel(frame, text="Tryb skali").grid(row=2, column=0, sticky="w", padx=14, pady=4)
        self.scale_mode_segmented = ctk.CTkSegmentedButton(
            frame, values=list(SCALE_MODE_LABELS.values()), command=self._on_scale_mode_change,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER, corner_radius=RADIUS_BTN)
        self.scale_mode_segmented.grid(row=2, column=1, columnspan=2, sticky="w", padx=(8, 16), pady=4)

        self.manual_scale_frame = ctk.CTkFrame(frame, fg_color="transparent")
        self.manual_scale_frame.grid(row=3, column=0, columnspan=3, sticky="ew", padx=14, pady=(4, 14))
        ctk.CTkLabel(self.manual_scale_frame, text="Ręczna skala (cm/px)").pack(side="left")
        manual_entry = ctk.CTkEntry(self.manual_scale_frame, textvariable=self.manual_cm_per_pixel_text,
                                     width=100, justify="right", **entry_kwargs())
        manual_entry.pack(side="left", padx=8)
        manual_entry.bind("<FocusOut>", self._on_manual_scale_focusout)
        ctk.CTkButton(self.manual_scale_frame, text="Zmierz z przykładowego zdjęcia...",
                       command=self._measure_scale_from_photo, **ghost_button_kwargs()).pack(side="left", padx=(8, 0))

    # -- Konfiguracja tab -------------------------------------------------

    def _build_config_tab(self, tab):
        """Bounded widgets for the config values that are safe to expose directly.

        Everything else (detection thresholds, ridge_alpha, morphology) is
        intentionally not here — it stays editable only via the raw YAML
        file for now.

        Processing-parameter widgets (brightness, HSV segmentation range,
        min. plant area, plant export format/normalized-image saving) start
        collapsed behind an "Ustawienia zaawansowane" toggle — most users
        never need to touch them. The CSV column checklist is the one
        exception kept always visible, since picking what ends up in
        data.csv is a routine, not an advanced, thing to do.
        """
        tab.grid_columnconfigure(0, weight=1)

        file_row = ctk.CTkFrame(tab, fg_color="transparent")
        file_row.grid(row=0, column=0, sticky="ew", pady=(4, 12))
        file_row.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(file_row, textvariable=self.config_file, **entry_kwargs()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(file_row, text="Wybierz...", width=90,
                       command=self.browse_config, **ghost_button_kwargs()).grid(row=0, column=1, padx=4)
        ctk.CTkButton(file_row, text="Odśwież", width=80,
                       command=self.load_config, **ghost_button_kwargs()).grid(row=0, column=2, padx=4)
        ctk.CTkButton(file_row, text="Otwórz w edytorze", width=130,
                       command=lambda: self._open_config_file(), **ghost_button_kwargs()).grid(
            row=0, column=3, padx=(4, 0))

        scroll = ctk.CTkScrollableFrame(tab, label_text="Ustawienia (bezpieczne do edycji)",
                                          corner_radius=RADIUS_CARD, label_text_color=ACCENT,
                                          label_font=ctk.CTkFont(size=13, weight="bold"))
        scroll.grid(row=1, column=0, sticky="nsew")
        tab.grid_rowconfigure(1, weight=1)
        scroll.grid_columnconfigure(0, weight=1)

        self.advanced_settings_visible = False
        self.advanced_toggle_btn = ctk.CTkButton(
            scroll, text="⚙️ Pokaż ustawienia zaawansowane", width=260,
            command=self._toggle_advanced_settings, **ghost_button_kwargs())
        self.advanced_toggle_btn.grid(row=0, column=0, sticky="w", pady=(0, 4))

        self.advanced_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        self.advanced_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.advanced_frame.grid_columnconfigure(0, weight=1)
        self._build_advanced_settings(self.advanced_frame)
        self.advanced_frame.grid_remove()  # collapsed by default

        self._section_label(scroll, "Kolumny w data.csv", row=2)
        next_row = self._build_csv_column_checklist(scroll, row=3)

        save_row = ctk.CTkFrame(scroll, fg_color="transparent")
        save_row.grid(row=next_row, column=0, sticky="w", pady=(12, 4))
        ctk.CTkButton(save_row, text="💾 Zapisz konfigurację", command=self.save_config,
                       **primary_button_kwargs()).pack(side="left")
        ctk.CTkLabel(save_row, text="  Zapisuje bieżące ustawienia do pliku (nadpisuje komentarze w YAML).",
                      font=ctk.CTkFont(size=11), text_color=("gray40", "gray60")).pack(side="left", padx=(8, 0))

    def _toggle_advanced_settings(self):
        """Show/hide the collapsed processing-parameter section and flip the toggle button's label."""
        self.advanced_settings_visible = not self.advanced_settings_visible
        if self.advanced_settings_visible:
            self.advanced_frame.grid()
            self.advanced_toggle_btn.configure(text="⚙️ Ukryj ustawienia zaawansowane")
        else:
            self.advanced_frame.grid_remove()
            self.advanced_toggle_btn.configure(text="⚙️ Pokaż ustawienia zaawansowane")

    def _build_advanced_settings(self, parent):
        """Processing-parameter widgets collapsed behind "Ustawienia zaawansowane".

        All widgets here are built eagerly (not deferred until first shown),
        since `load_config`/`save_config` read and write them unconditionally
        regardless of whether the section happens to be visible.
        """
        self._section_label(parent, "Normalizacja kolorów", row=0)
        self.brightness_slider = self._slider_row(
            parent, row=1, label="Wzmocnienie jasności", from_=0.5, to=2.0, value_fmt="{:.2f}")

        self._section_label(parent, "Segmentacja rośliny (zakres zieleni HSV)", row=2)
        self.h_min_slider = self._slider_row(parent, row=3, label="Odcień (H) min", from_=0, to=179, is_int=True)
        self.h_max_slider = self._slider_row(parent, row=4, label="Odcień (H) maks", from_=0, to=179, is_int=True)
        self.s_min_slider = self._slider_row(parent, row=5, label="Nasycenie (S) min", from_=0, to=255, is_int=True)
        self.v_min_slider = self._slider_row(parent, row=6, label="Jasność (V) min", from_=0, to=255, is_int=True)
        self.exclude_bottom_slider = self._slider_row(
            parent, row=7, label="Przytnij dół zdjęcia (%, np. doniczka)", from_=0, to=50, value_fmt="{:.0f}")

        min_area_row = ctk.CTkFrame(parent, fg_color="transparent")
        min_area_row.grid(row=8, column=0, sticky="ew", pady=6)
        min_area_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(min_area_row, text="Minimalna powierzchnia rośliny (px)").grid(row=0, column=0, sticky="w")
        min_area_entry = ctk.CTkEntry(min_area_row, textvariable=self.min_area_text, width=100, justify="right",
                                       **entry_kwargs())
        min_area_entry.grid(row=0, column=2, padx=(8, 0))
        min_area_entry.bind("<FocusOut>", self._on_min_area_focusout)

        self._section_label(parent, "Zapis wyników", row=9)
        format_row = ctk.CTkFrame(parent, fg_color="transparent")
        format_row.grid(row=10, column=0, sticky="ew", pady=6)
        ctk.CTkLabel(format_row, text="Format zapisu wyciętej rośliny").grid(row=0, column=0, sticky="w")
        ctk.CTkOptionMenu(format_row, values=["png", "jpg"], variable=self.plant_format, width=100,
                           corner_radius=RADIUS_BTN, fg_color=ACCENT, button_color=ACCENT_HOVER,
                           button_hover_color=ACCENT_HOVER).grid(row=0, column=1, padx=(8, 0))
        ctk.CTkLabel(format_row, text="(PNG zachowuje przezroczyste tło, JPG nie)",
                      font=ctk.CTkFont(size=11), text_color=("gray40", "gray60")).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        ctk.CTkSwitch(parent, text="Zapisuj też znormalizowane zdjęcie całej sceny",
                       variable=self.save_normalized, **switch_kwargs()).grid(row=11, column=0, sticky="w", pady=(10, 6))

    def _section_label(self, parent, text, row):
        """A bold sub-section header inside the Konfiguracja scroll area, with a
        small accent bar so sections scan as distinct blocks while scrolling."""
        wrapper = ctk.CTkFrame(parent, fg_color="transparent")
        wrapper.grid(row=row, column=0, sticky="w", pady=(16 if row else 0, 6))
        ctk.CTkFrame(wrapper, width=4, height=16, fg_color=ACCENT, corner_radius=2).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(wrapper, text=text, font=ctk.CTkFont(size=13, weight="bold"), text_color=ACCENT).pack(side="left")

    def _build_csv_column_checklist(self, parent, row: int) -> int:
        """Checkboxes for every optional `data.csv` column, plus select-all/none.

        `filename` is always included (it's how rows are identified) so it
        isn't offered as a checkbox — there's no way to end up with an
        empty column selection.

        Args:
            parent: the scrollable frame to place this section in.
            row: first free grid row in `parent`.

        Returns:
            The next free grid row after this section, so the caller can't
            place something else on top of it by hand-counting rows wrong
            (exactly what happened here before: the "Zapisz konfigurację"
            button used to overlap this checklist).
        """
        ctk.CTkLabel(parent, text="„Nazwa pliku” jest zawsze dołączona.",
                     font=ctk.CTkFont(size=11), text_color=("gray40", "gray60")).grid(
            row=row, column=0, sticky="w", pady=(0, 6))

        columns_frame = ctk.CTkFrame(parent, fg_color="transparent")
        columns_frame.grid(row=row + 1, column=0, sticky="ew")

        optional_columns = [c for c in AVAILABLE_CSV_COLUMNS if c[0] != 'filename']
        n_cols = 2
        for i, (key, label, default_enabled) in enumerate(optional_columns):
            var = ctk.BooleanVar(value=default_enabled)
            self.csv_column_vars[key] = var
            ctk.CTkCheckBox(columns_frame, text=label, variable=var, **checkbox_kwargs()).grid(
                row=i // n_cols, column=i % n_cols, sticky="w", padx=(0, 20), pady=2)

        select_row = ctk.CTkFrame(parent, fg_color="transparent")
        select_row.grid(row=row + 2, column=0, sticky="w", pady=(8, 0))
        ctk.CTkButton(select_row, text="Zaznacz wszystkie", width=140,
                       command=lambda: self._set_all_csv_columns(True), **ghost_button_kwargs()).pack(side="left")
        ctk.CTkButton(select_row, text="Odznacz wszystkie", width=140,
                       command=lambda: self._set_all_csv_columns(False), **ghost_button_kwargs()).pack(
            side="left", padx=(8, 0))

        return row + 3

    def _set_all_csv_columns(self, value: bool):
        """Check/uncheck every optional CSV column checkbox."""
        for var in self.csv_column_vars.values():
            var.set(value)

    def _slider_row(self, parent, row, label, from_, to, is_int=False, value_fmt="{:.0f}"):
        """A labeled slider with a live value readout. Returns the slider widget."""
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)

        value_label = ctk.CTkLabel(parent, text="", width=48)

        def on_change(raw_value):
            value = int(round(float(raw_value))) if is_int else float(raw_value)
            value_label.configure(text=value_fmt.format(value))

        slider = ctk.CTkSlider(parent, from_=from_, to=to, command=on_change, width=220,
                                 progress_color=ACCENT, button_color=ACCENT, button_hover_color=ACCENT_HOVER)
        slider.grid(row=row, column=1, sticky="e", padx=(12, 8), pady=4)
        value_label.grid(row=row, column=2, sticky="w")
        on_change(from_)
        return slider

    def _slider_value(self, slider, is_int=False):
        """Read a slider's current value, coerced to int if this is an integer field."""
        value = slider.get()
        return int(round(value)) if is_int else value

    def _set_slider(self, slider, value):
        """Set a slider's position and refresh its live value label (`.set()` alone doesn't)."""
        slider.set(value)
        slider.cget("command")(value)

    def _on_min_area_focusout(self, event=None):
        """Clamp the min-area field to a positive integer when the user leaves it."""
        try:
            value = int(float(self.min_area_text.get()))
        except ValueError:
            value = 500
        self.min_area_text.set(str(max(1, value)))

    def _on_chart_size_focusout(self, event=None):
        """Clamp the chart-size field to a positive number when the user leaves it."""
        try:
            value = float(self.chart_size_cm_text.get())
            if value <= 0:
                raise ValueError
        except ValueError:
            value = 10.0
        self.chart_size_cm_text.set(str(value))

    def _on_manual_scale_focusout(self, event=None):
        """Clamp the manual cm/px field to a positive number, or leave it blank."""
        text = self.manual_cm_per_pixel_text.get().strip()
        if not text:
            return
        try:
            value = float(text)
            if value <= 0:
                raise ValueError
        except ValueError:
            self.manual_cm_per_pixel_text.set("")
            return
        self.manual_cm_per_pixel_text.set(str(value))

    def _on_scale_mode_change(self, selected_label=None):
        """Enable the manual scale entry/button only when manual mode is selected."""
        is_manual = self.scale_mode_segmented.get() == SCALE_MODE_LABELS['manual']
        state = "normal" if is_manual else "disabled"
        for child in self.manual_scale_frame.winfo_children():
            child.configure(state=state)

    def _measure_scale_from_photo(self):
        """Detect the chart in a user-picked sample photo and fill in the manual cm/px field."""
        file = ask_open_filename(
            self.root, title="Wybierz przykładowe zdjęcie z widocznym wzorcem kolorów",
            filetypes=[("Zdjęcia", "*.jpg *.jpeg *.JPG *.JPEG *.png *.PNG"), ("Wszystkie pliki", "*.*")])
        if not file:
            return

        try:
            chart_size_cm = float(self.chart_size_cm_text.get())
        except ValueError:
            show_error(self.root, "Błąd", "Najpierw ustaw poprawny rozmiar wzorca (cm).")
            return

        img = cv2.imread(file)
        if img is None:
            show_error(self.root, "Błąd", f"Nie udało się wczytać zdjęcia:\n{file}")
            return

        chart_result = ColorChartDetector(self.full_config.get('color_chart', {})).detect_chart(img)
        if chart_result is None:
            show_warning(self.root, "Nie znaleziono", "Nie wykryto wzorca kolorów na tym zdjęciu.")
            return

        _, chart_bbox = chart_result
        cm_per_pixel = ScaleCalibrator({}).compute_cm_per_pixel(chart_bbox, chart_size_cm)
        self.manual_cm_per_pixel_text.set(str(round(cm_per_pixel, 6)))
        self.log(f"Zmierzono skalę z „{Path(file).name}”: {cm_per_pixel:.6f} cm/px")

    # -- Wyniki tab --------------------------------------------------------

    def _build_results_tab(self, tab):
        """Processing log plus buttons to open the results folder/CSV."""
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.log_textbox = ctk.CTkTextbox(tab, wrap="word", state="disabled",
                                            corner_radius=RADIUS_CARD, border_width=1, border_color=CARD_BORDER,
                                            border_spacing=10, font=ctk.CTkFont(family="Courier", size=12))
        self.log_textbox.grid(row=0, column=0, sticky="nsew")

        buttons = ctk.CTkFrame(tab, fg_color="transparent")
        buttons.grid(row=1, column=0, sticky="w", pady=(10, 0))
        ctk.CTkButton(buttons, text="📂 Otwórz folder wyników",
                       command=lambda: self._open_folder(self.output_folder.get()),
                       **ghost_button_kwargs()).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkButton(buttons, text="📄 Otwórz CSV", command=self.open_csv,
                       **ghost_button_kwargs()).grid(row=0, column=1, padx=8)
        ctk.CTkButton(buttons, text="🗑️ Wyczyść log", command=self.clear_log,
                       **ghost_button_kwargs()).grid(row=0, column=2, padx=8)
        ctk.CTkButton(buttons, text="💾 Zapisz log", command=self.save_log,
                       **ghost_button_kwargs()).grid(row=0, column=3, padx=8)

    # ------------------------------------------------------------------
    # Folder/file pickers
    # ------------------------------------------------------------------

    def browse_input(self):
        """Open a directory picker for the input folder."""
        folder = ask_directory(self.root, title="Wybierz folder ze zdjęciami", initialdir=self.input_folder.get())
        if folder:
            self.input_folder.set(folder)

    def browse_output(self):
        """Open a directory picker for the output folder."""
        folder = ask_directory(self.root, title="Wybierz folder wyników", initialdir=self.output_folder.get())
        if folder:
            self.output_folder.set(folder)

    def browse_config(self):
        """Open a file picker for the config.yaml path, then reload it."""
        file = ask_open_filename(self.root, title="Wybierz plik konfiguracji", initialdir=".",
                                  filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")])
        if file:
            self.config_file.set(file)
            self.load_config()

    def _open_folder(self, folder):
        """Open a folder in the OS file manager, or warn if it doesn't exist yet."""
        path = Path(folder)
        if not path.exists():
            show_warning(self.root, "Ostrzeżenie", f"Folder nie istnieje:\n{folder}")
            return
        open_path(path)

    def _open_config_file(self):
        """Open the current config file in the OS default editor."""
        path = Path(self.config_file.get())
        if not path.exists():
            show_warning(self.root, "Ostrzeżenie", f"Plik nie istnieje:\n{path}")
            return
        open_path(path)

    def open_csv(self):
        """Open data.csv from the output folder in the OS default app."""
        csv_path = Path(self.output_folder.get()) / "data.csv"
        if not csv_path.exists():
            show_warning(self.root, "Ostrzeżenie", "Plik data.csv nie istnieje.\nUruchom najpierw analizę.")
            return
        open_path(csv_path)

    # ------------------------------------------------------------------
    # Config load/save/sync
    # ------------------------------------------------------------------

    def load_config(self):
        """Load the config file into `self.full_config` and refresh every widget from it."""
        config_path = Path(self.config_file.get())
        if not config_path.exists():
            self.log(f"Plik konfiguracji nie istnieje: {config_path}")
            return

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.full_config = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            show_error(self.root, "Błąd", f"Nieprawidłowy YAML:\n{e}")
            return

        self._refresh_widgets_from_config()
        self.log(f"Wczytano konfigurację z: {config_path}")

    def _refresh_widgets_from_config(self):
        """Push values from `self.full_config` into every bound widget."""
        cfg = self.full_config
        self.input_folder.set(cfg.get('input_folder', self.input_folder.get()))
        self.output_folder.set(cfg.get('output_folder', self.output_folder.get()))

        output_cfg = cfg.get('output', {})
        self.debug_mode.set(output_cfg.get('debug', False))
        self.save_normalized.set(output_cfg.get('save_normalized', True))
        self.plant_format.set(output_cfg.get('plant_format', 'png'))

        normalization_cfg = cfg.get('normalization', {})
        self.color_correction.set(normalization_cfg.get('enabled', True))
        self._set_slider(self.brightness_slider, normalization_cfg.get('brightness_boost', 1.2))

        seg_cfg = cfg.get('segmentation', {})
        hsv = seg_cfg.get('hsv_green', {})
        self._set_slider(self.h_min_slider, hsv.get('h_min', 35))
        self._set_slider(self.h_max_slider, hsv.get('h_max', 90))
        self._set_slider(self.s_min_slider, hsv.get('s_min', 60))
        self._set_slider(self.v_min_slider, hsv.get('v_min', 40))
        self._set_slider(self.exclude_bottom_slider, seg_cfg.get('exclude_bottom_percent', 0))
        self.min_area_text.set(str(seg_cfg.get('min_area', 500)))

        color_chart_cfg = cfg.setdefault('color_chart', {'grid_rows': 0, 'grid_cols': 0, 'patches': []})
        self.chart_editor.set_config(color_chart_cfg)
        self.chart_size_cm_text.set(str(color_chart_cfg.get('chart_size_cm', 10.0)))

        scale_cfg = cfg.get('scale', {})
        self.scale_mode_segmented.set(SCALE_MODE_LABELS.get(scale_cfg.get('mode', 'auto'), SCALE_MODE_LABELS['auto']))
        self._on_scale_mode_change()
        manual_value = scale_cfg.get('manual_cm_per_pixel')
        self.manual_cm_per_pixel_text.set('' if manual_value is None else str(manual_value))

        selected_columns = set(output_cfg.get('csv_columns') or [key for key, _, _ in AVAILABLE_CSV_COLUMNS])
        for key, var in self.csv_column_vars.items():
            var.set(key in selected_columns)

    def _validate_widgets(self) -> bool:
        """Check widget-editable values are internally consistent before a run.

        Returns:
            True if OK to proceed; otherwise shows an error dialog and
            returns False.
        """
        if self._slider_value(self.h_min_slider, is_int=True) > self._slider_value(self.h_max_slider, is_int=True):
            show_error(
                self.root, "Błąd konfiguracji",
                "Zakres odcienia (H): wartość 'min' jest większa niż 'maks'. Popraw suwaki w zakładce Konfiguracja."
            )
            return False

        try:
            if float(self.chart_size_cm_text.get()) <= 0:
                raise ValueError
        except ValueError:
            show_error(self.root, "Błąd konfiguracji", "Rozmiar wzorca (cm) musi być liczbą dodatnią.")
            return False

        manual_text = self.manual_cm_per_pixel_text.get().strip()
        if manual_text:
            try:
                if float(manual_text) <= 0:
                    raise ValueError
            except ValueError:
                show_error(self.root, "Błąd konfiguracji",
                           "Ręczna skala (cm/px) musi być liczbą dodatnią (lub puste pole).")
                return False

        return True

    def _sync_widgets_to_config(self):
        """Write every bound widget's current value into `self.full_config`, in place."""
        cfg = self.full_config
        cfg['input_folder'] = self.input_folder.get()
        cfg['output_folder'] = self.output_folder.get()

        cfg.setdefault('output', {})
        cfg['output']['debug'] = self.debug_mode.get()
        cfg['output']['save_normalized'] = self.save_normalized.get()
        cfg['output']['plant_format'] = self.plant_format.get()

        cfg.setdefault('normalization', {})
        cfg['normalization']['enabled'] = self.color_correction.get()
        cfg['normalization']['brightness_boost'] = round(self._slider_value(self.brightness_slider), 2)

        cfg.setdefault('segmentation', {})
        cfg['segmentation'].setdefault('hsv_green', {})
        cfg['segmentation']['hsv_green']['h_min'] = self._slider_value(self.h_min_slider, is_int=True)
        cfg['segmentation']['hsv_green']['h_max'] = self._slider_value(self.h_max_slider, is_int=True)
        cfg['segmentation']['hsv_green']['s_min'] = self._slider_value(self.s_min_slider, is_int=True)
        cfg['segmentation']['hsv_green']['v_min'] = self._slider_value(self.v_min_slider, is_int=True)
        cfg['segmentation']['exclude_bottom_percent'] = round(self._slider_value(self.exclude_bottom_slider), 1)
        cfg['segmentation']['min_area'] = int(self.min_area_text.get())

        cfg.setdefault('color_chart', {})['chart_size_cm'] = float(self.chart_size_cm_text.get())

        cfg.setdefault('scale', {})
        cfg['scale']['mode'] = SCALE_LABEL_TO_MODE.get(self.scale_mode_segmented.get(), 'auto')
        manual_text = self.manual_cm_per_pixel_text.get().strip()
        cfg['scale']['manual_cm_per_pixel'] = float(manual_text) if manual_text else None

        cfg['output']['csv_columns'] = ['filename'] + [
            key for key, _, _ in AVAILABLE_CSV_COLUMNS if key != 'filename' and self.csv_column_vars[key].get()
        ]

    def save_config(self):
        """Persist the currently edited config to `self.config_file`, after user confirmation."""
        if not ask_yes_no(
                self.root, "Zapisać konfigurację?",
                "Zapisze bieżące ustawienia do pliku:\n"
                f"{self.config_file.get()}\n\n"
                "Komentarze i formatowanie istniejącego pliku YAML zostaną zastąpione."):
            return

        if not self._validate_widgets():
            return

        self._sync_widgets_to_config()
        try:
            with open(self.config_file.get(), 'w', encoding='utf-8') as f:
                yaml.safe_dump(self.full_config, f, allow_unicode=True, sort_keys=False)
        except OSError as e:
            show_error(self.root, "Błąd", f"Nie udało się zapisać pliku:\n{e}")
            return

        self.log(f"Zapisano konfigurację do: {self.config_file.get()}")
        show_info(self.root, "Zapisano", "Konfiguracja została zapisana.")

    # ------------------------------------------------------------------
    # Log
    # ------------------------------------------------------------------

    def log(self, message: str):
        """Append a line to the log. Safe to call from a background thread."""
        self.root.after(0, self._append_log, message)

    def _append_log(self, message: str):
        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", message + "\n")
        self.log_textbox.see("end")
        self.log_textbox.configure(state="disabled")

    def clear_log(self):
        """Clear the log widget."""
        self.log_textbox.configure(state="normal")
        self.log_textbox.delete("1.0", "end")
        self.log_textbox.configure(state="disabled")

    def save_log(self):
        """Save the log widget's contents to a text file the user picks."""
        file = ask_save_filename(self.root, title="Zapisz log", defaultextension=".txt",
                                  filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if file:
            with open(file, 'w', encoding='utf-8') as f:
                f.write(self.log_textbox.get("1.0", "end"))
            show_info(self.root, "Sukces", f"Log zapisany do:\n{file}")

    def show_help(self):
        """Show a short usage summary."""
        show_info(self.root, "Pomoc", (
            "PODSTAWOWE UŻYCIE:\n"
            "1. Wybierz folder ze zdjęciami (JPG/JPEG lub PNG)\n"
            "2. Wybierz folder wyników\n"
            "3. Kliknij „Uruchom analizę”\n\n"
            "WYMAGANIA DLA ZDJĘĆ:\n"
            "• Format JPG/JPEG lub PNG\n"
            "• Widoczny próbnik kolorów (opcjonalnie)\n"
            "• Jednolite tło kontrastujące z rośliną\n\n"
            "WYNIKI:\n"
            "• data.csv — dane tabelaryczne\n"
            "• plants/*.png — wycięte rośliny\n"
            "• normalized/*.jpg — znormalizowane obrazy\n\n"
            "Zakładka „Konfiguracja” pozwala bezpiecznie dostroić\n"
            "segmentację i normalizację bez ręcznej edycji YAML."
        ))

    # ------------------------------------------------------------------
    # Run / stop
    # ------------------------------------------------------------------

    def run_analysis(self):
        """Validate inputs, then start the analysis in a background thread."""
        if self.processing:
            show_warning(self.root, "Ostrzeżenie", "Analiza już trwa!")
            return

        input_path = Path(self.input_folder.get())
        if not input_path.exists():
            show_error(self.root, "Błąd", f"Folder wejściowy nie istnieje:\n{input_path}")
            return

        output_path = Path(self.output_folder.get())
        try:
            output_path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            show_error(
                self.root, "Błąd",
                f"Nie można zapisywać w folderze wynikowym:\n{output_path}\n\n{e}\n\n"
                "Wybierz inny folder (np. wewnątrz swojego folderu domowego)."
            )
            return

        config_path = Path(self.config_file.get())
        if not config_path.exists():
            show_error(self.root, "Błąd", f"Plik konfiguracji nie istnieje:\n{config_path}")
            return

        if not self._validate_widgets():
            return

        self.processing = True
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress_bar.set(0)
        self.status_dot.configure(text_color=ACCENT)
        self.status_label.configure(text="Przetwarzanie...")
        self.clear_log()

        threading.Thread(target=self.run_analysis_thread, daemon=True).start()

    def run_analysis_thread(self):
        """Background worker: builds the config from the widgets and runs the pipeline.

        Delegates all actual processing to `PlantColorAnalyzer` (main.py),
        the same pipeline the CLI uses, so GUI and CLI never drift apart.
        """
        try:
            self._sync_widgets_to_config()
            config = copy.deepcopy(self.full_config)
            config['input_folder'] = self.input_folder.get()
            config['output_folder'] = self.output_folder.get()

            self.log("=" * 80)
            self.log("🌱 Plant Color Analysis — start")
            self.log("=" * 80)
            self.log(f"📁 Folder wejściowy: {config['input_folder']}")
            self.log(f"💾 Folder wyjściowy: {config['output_folder']}")
            self.log(f"🎨 Korekcja kolorów: {'TAK' if config['normalization']['enabled'] else 'NIE'}")
            self.log(f"🔍 Tryb debug: {'TAK' if config['output']['debug'] else 'NIE'}")
            self.log("")

            analyzer = PlantColorAnalyzer(
                config=config,
                log_callback=self.log,
                should_continue=lambda: self.processing,
            )

            image_files = analyzer.loader.get_image_files()
            if not image_files:
                self.log("❌ Nie znaleziono zdjęć w folderze wejściowym!")
                self.root.after(0, self.processing_complete, False)
                return

            self.log(f"📸 Znaleziono {len(image_files)} zdjęć\n")

            success_count = 0
            for i, image_path in enumerate(image_files, 1):
                if not self.processing:
                    self.log("\n⏹ Analiza zatrzymana przez użytkownika")
                    break

                self.log(f"[{i}/{len(image_files)}] Przetwarzam: {image_path.name}")
                if analyzer.process_image(image_path):
                    success_count += 1
                    self.log("  ✓ Sukces")
                else:
                    last_error = analyzer.processing_log[-1].get('error', 'nieznany błąd')
                    self.log(f"  ✗ {last_error}")
                self.log("")
                self.root.after(0, self.progress_bar.set, i / len(image_files))

            self.log("💾 Zapisywanie wyników...")
            analyzer.exporter.save_csv()
            save_processing_log(analyzer.processing_log, Path(config['output_folder']))
            self.log("=" * 80)
            self.log("✅ Analiza zakończona!")
            self.root.after(0, self.processing_complete, True)

        except Exception as e:
            self.log(f"\n❌ BŁĄD KRYTYCZNY: {e}")
            self.root.after(0, self.processing_complete, False)

    def processing_complete(self, success: bool):
        """Restore the UI to its idle state after a run finishes or is stopped."""
        self.processing = False
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

        if success:
            self.status_dot.configure(text_color=STATUS_OK)
            self.status_label.configure(text="Analiza zakończona pomyślnie!")
            show_info(self.root, "Sukces", f"Analiza zakończona!\n\nWyniki zapisane w folderze:\n"
                                            f"{self.output_folder.get()}")
        else:
            self.status_dot.configure(text_color=STATUS_ERROR)
            self.status_label.configure(text="Analiza zakończona z błędami")

    def stop_analysis(self):
        """Ask for confirmation, then signal the background thread to stop after the current image."""
        if ask_yes_no(self.root, "Potwierdzenie",
                      "Czy na pewno chcesz zatrzymać analizę?\nDotychczasowe wyniki zostaną zapisane."):
            self.processing = False
            self.log("\n⏹ Zatrzymywanie...")


def main():
    """GUI entry point."""
    root = ctk.CTk()
    app = PlantAnalysisGUI(root)

    def on_closing():
        if app.processing:
            if not ask_yes_no(root, "Potwierdzenie",
                               "Analiza jest w trakcie.\nCzy na pewno chcesz zakończyć program?"):
                return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == '__main__':
    main()