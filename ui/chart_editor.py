"""
Visual editor for the color reference chart layout.

Renders the `grid_rows x grid_cols` chart as a clickable grid of colored
cells — one per configured patch; empty cells show a dashed placeholder.
Clicking a cell opens a small dialog to add/edit/remove its patch.

The widget maintains, by construction, the same invariants
`ColorChartDetector._validate_patches` enforces at pipeline runtime: unique
patch labels, at most one `role: white_reference` patch, and every patch
in-bounds of the current grid. That means a config produced by this editor
can never fail that validation, instead of failing loudly when an analysis
run starts.
"""
import tkinter as tk
from tkinter import colorchooser, messagebox
from typing import Any, Callable, Dict, List, Optional

import customtkinter as ctk

from ui.platform_utils import ask_yes_no, nudge_redraw
from ui.style import (
    ACCENT, ACCENT_HOVER,
    primary_button_kwargs, ghost_button_kwargs, danger_button_kwargs, checkbox_kwargs, entry_kwargs,
)

CELL_SIZE = 72
CELL_MARGIN = 4
GRID_PAD = 6
CELL_RADIUS = 10


class ChartGridEditor(ctk.CTkFrame):
    """Embeddable widget: a clickable grid representing the color chart layout."""

    def __init__(self, parent, color_chart_config: dict,
                 on_change: Optional[Callable[[str], None]] = None):
        """
        Args:
            parent: parent Tk/CTk widget.
            color_chart_config: the `color_chart` section of the app
                config. Only its `grid_rows`, `grid_cols`, and `patches`
                keys are read/mutated here — `chart_size_cm` and
                `detection` are left untouched.
            on_change: optional callback invoked with a short human-readable
                description after every successful edit (e.g. to log it).
        """
        super().__init__(parent, fg_color="transparent")
        self.config = color_chart_config
        self._on_change = on_change
        self._cell_size = CELL_SIZE

        self._build_toolbar()
        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0)
        self.canvas.pack(padx=4, pady=(0, 4))
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self._redraw()

    def set_config(self, color_chart_config: dict):
        """Rebind to a (possibly newly-loaded) `color_chart` config dict and redraw.

        Args:
            color_chart_config: the new `color_chart` section to edit.
        """
        self.config = color_chart_config
        self._redraw()

    # ------------------------------------------------------------------
    # Toolbar
    # ------------------------------------------------------------------

    def _build_toolbar(self):
        toolbar = ctk.CTkFrame(self, fg_color="transparent")
        toolbar.pack(fill="x", padx=4, pady=(4, 6))

        ctk.CTkLabel(toolbar, text="Rozmiar siatki:", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkButton(toolbar, text="− wiersz", width=70,
                       command=lambda: self._resize_grid(rows_delta=-1), **ghost_button_kwargs()).pack(
            side="left", padx=(8, 2))
        ctk.CTkButton(toolbar, text="+ wiersz", width=70,
                       command=lambda: self._resize_grid(rows_delta=1), **ghost_button_kwargs()).pack(
            side="left", padx=2)
        ctk.CTkButton(toolbar, text="− kolumna", width=80,
                       command=lambda: self._resize_grid(cols_delta=-1), **ghost_button_kwargs()).pack(
            side="left", padx=(12, 2))
        ctk.CTkButton(toolbar, text="+ kolumna", width=80,
                       command=lambda: self._resize_grid(cols_delta=1), **ghost_button_kwargs()).pack(
            side="left", padx=2)

    # ------------------------------------------------------------------
    # Patch data access
    # ------------------------------------------------------------------

    def _patches(self) -> List[Dict[str, Any]]:
        return self.config.setdefault('patches', [])

    def _patch_at(self, row: int, col: int) -> Optional[Dict[str, Any]]:
        for patch in self._patches():
            if patch['row'] == row and patch['col'] == col:
                return patch
        return None

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _canvas_bg(self) -> str:
        """Best-effort match to CTk's current frame background, so the canvas
        doesn't look like a plain-Tk widget dropped into a themed window."""
        try:
            fg_color = ctk.ThemeManager.theme["CTkFrame"]["fg_color"]
            return fg_color[1] if ctk.get_appearance_mode() == "Dark" else fg_color[0]
        except (KeyError, IndexError, AttributeError):
            return "#2b2b2b" if ctk.get_appearance_mode() == "Dark" else "#dbdbdb"

    def _redraw(self):
        """Redraw the whole grid from `self.config`."""
        self.canvas.delete("all")
        rows = self.config.get('grid_rows', 0)
        cols = self.config.get('grid_cols', 0)

        width = max(cols, 1) * CELL_SIZE + GRID_PAD * 2
        height = max(rows, 1) * CELL_SIZE + GRID_PAD * 2
        self.canvas.configure(width=width, height=height, bg=self._canvas_bg())

        for row in range(rows):
            for col in range(cols):
                self._draw_cell(row, col)

    def _round_rect(self, x1, y1, x2, y2, radius, **kwargs):
        """Draw a rounded rectangle on the canvas (tkinter has no native one)."""
        points = [
            x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
            x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
            x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1,
        ]
        return self.canvas.create_polygon(points, smooth=True, **kwargs)

    def _draw_cell(self, row: int, col: int):
        x1 = GRID_PAD + col * CELL_SIZE
        y1 = GRID_PAD + row * CELL_SIZE
        x2, y2 = x1 + CELL_SIZE - CELL_MARGIN, y1 + CELL_SIZE - CELL_MARGIN

        patch = self._patch_at(row, col)
        if patch is None:
            self._round_rect(x1, y1, x2, y2, CELL_RADIUS, fill="", outline=ACCENT, width=1.5, dash=(3, 2))
            self.canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2, text="+", fill=ACCENT,
                                     font=("TkDefaultFont", 18))
            return

        r, g, b = patch['rgb']
        color = f'#{r:02x}{g:02x}{b:02x}'
        text_color = "white" if (r + g + b) < 400 else "black"

        self._round_rect(x1, y1, x2, y2, CELL_RADIUS, fill=color, outline="#555555", width=1)
        self.canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2 - 6, text=patch['label'],
                                 fill=text_color, font=("TkDefaultFont", 9, "bold"))
        if patch.get('role') == 'white_reference':
            self.canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2 + 10, text="★ biały punkt",
                                     fill=text_color, font=("TkDefaultFont", 7))

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def _on_canvas_click(self, event):
        rows = self.config.get('grid_rows', 0)
        cols = self.config.get('grid_cols', 0)
        col = (event.x - GRID_PAD) // CELL_SIZE
        row = (event.y - GRID_PAD) // CELL_SIZE
        if 0 <= row < rows and 0 <= col < cols:
            self._open_patch_dialog(int(row), int(col))

    def _open_patch_dialog(self, row: int, col: int):
        patch = self._patch_at(row, col)
        dialog = PatchEditDialog(self, row, col, patch, self._patches())
        self.wait_window(dialog)

        if dialog.result == 'save':
            self._apply_patch_edit(row, col, dialog.values)
        elif dialog.result == 'delete':
            self._delete_patch(row, col)

    def _apply_patch_edit(self, row: int, col: int, values: dict):
        patches = self._patches()
        existing = self._patch_at(row, col)

        if values['white_reference']:
            for other in patches:
                if other is not existing:
                    other.pop('role', None)

        new_patch = {'row': row, 'col': col, 'label': values['label'], 'rgb': values['rgb']}
        if values['weight'] is not None:
            new_patch['weight'] = values['weight']
        if values['white_reference']:
            new_patch['role'] = 'white_reference'

        if existing is not None:
            patches[patches.index(existing)] = new_patch
        else:
            patches.append(new_patch)

        self._redraw()
        if self._on_change:
            self._on_change(f"Wzorzec kolorów: zapisano pole ({row},{col}) „{values['label']}”")

    def _delete_patch(self, row: int, col: int):
        patch = self._patch_at(row, col)
        if patch is None:
            return
        self._patches().remove(patch)
        self._redraw()
        if self._on_change:
            self._on_change(f"Wzorzec kolorów: usunięto pole ({row},{col})")

    def _resize_grid(self, rows_delta: int = 0, cols_delta: int = 0):
        """Grow/shrink the grid, dropping any patches left outside the new bounds
        after asking the user to confirm."""
        rows = self.config.get('grid_rows', 0) + rows_delta
        cols = self.config.get('grid_cols', 0) + cols_delta
        if rows < 1 or cols < 1:
            return

        dropped = [p for p in self._patches() if p['row'] >= rows or p['col'] >= cols]
        if dropped:
            labels = ", ".join(f"„{p['label']}”" for p in dropped)
            if not ask_yes_no(
                    self.winfo_toplevel(), "Potwierdzenie",
                    f"Zmniejszenie siatki do {rows}x{cols} usunie {len(dropped)} "
                    f"pole/pola poza nowym obszarem: {labels}.\n\nKontynuować?",
                    parent=self.winfo_toplevel()):
                return
            for patch in dropped:
                self._patches().remove(patch)

        self.config['grid_rows'] = rows
        self.config['grid_cols'] = cols
        self._redraw()
        if self._on_change:
            self._on_change(f"Wzorzec kolorów: zmieniono rozmiar siatki na {rows}x{cols}")


class PatchEditDialog(ctk.CTkToplevel):
    """Modal dialog to add, edit, or remove one patch of the color chart."""

    def __init__(self, parent, row: int, col: int, patch: Optional[dict], all_patches: List[dict]):
        """
        Args:
            parent: parent widget (the `ChartGridEditor`).
            row: grid row of the cell being edited.
            col: grid column of the cell being edited.
            patch: the existing patch dict at (row, col), or None if empty.
            all_patches: the live list of every patch, used to check label
                uniqueness against everything except `patch` itself.
        """
        super().__init__(parent)
        self.title(f"Pole ({row}, {col})")
        self.geometry("480x420")
        self.resizable(True, True)
        self.minsize(420, 380)
        self.transient(parent.winfo_toplevel())

        self.row, self.col = row, col
        self.existing_patch = patch
        self.all_patches = all_patches
        self.result: Optional[str] = None
        self.values: Optional[dict] = None
        self._rgb = tuple(patch['rgb']) if patch else (200, 200, 200)

        self.label_var = ctk.StringVar(value=patch['label'] if patch else "")
        self.weight_var = ctk.StringVar(value=str(patch['weight']) if patch and 'weight' in patch else "")
        self.white_ref_var = ctk.BooleanVar(value=bool(patch and patch.get('role') == 'white_reference'))

        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self._build_ui()

        # `wait_visibility()` blocks until the window is actually drawable —
        # unlike a fixed `after(10, ...)` delay, this can't race ahead of the
        # window manager and grab a not-yet-viewable window, which is what
        # produced a stuck/inconsistent grab (the whole app then refusing to
        # respond to any *other* window, not just this dialog, until something
        # external forced a redraw).
        self.wait_visibility()
        self.grab_set()

    def _build_ui(self):
        ctk.CTkLabel(self, text="Etykieta (unikalna nazwa)").pack(anchor="w", padx=16, pady=(16, 2))
        ctk.CTkEntry(self, textvariable=self.label_var, **entry_kwargs()).pack(fill="x", padx=16)

        ctk.CTkLabel(self, text="Kolor referencyjny").pack(anchor="w", padx=16, pady=(14, 2))
        color_row = ctk.CTkFrame(self, fg_color="transparent")
        color_row.pack(fill="x", padx=16)
        self.swatch = ctk.CTkLabel(color_row, text="", width=52, height=32,
                                    fg_color=self._hex(), corner_radius=8)
        self.swatch.pack(side="left")
        ctk.CTkButton(color_row, text="Wybierz kolor...", command=self._pick_color,
                       **ghost_button_kwargs()).pack(side="left", padx=8)

        ctk.CTkLabel(self, text="Waga (opcjonalnie — wyższa = ważniejsza przy korekcji)").pack(
            anchor="w", padx=16, pady=(14, 2))
        ctk.CTkEntry(self, textvariable=self.weight_var, **entry_kwargs()).pack(fill="x", padx=16)

        ctk.CTkCheckBox(self, text="To pole to biały punkt odniesienia\n(używany do balansu bieli)",
                         variable=self.white_ref_var, **checkbox_kwargs()).pack(anchor="w", padx=16, pady=(16, 4))

        button_row = ctk.CTkFrame(self, fg_color="transparent")
        button_row.pack(fill="x", padx=16, pady=16, side="bottom")
        if self.existing_patch is not None:
            ctk.CTkButton(button_row, text="Usuń pole", command=self._on_delete,
                          **danger_button_kwargs()).pack(side="left")
        ctk.CTkButton(button_row, text="Anuluj", command=self._on_cancel,
                      **ghost_button_kwargs()).pack(side="right")
        ctk.CTkButton(button_row, text="Zapisz", command=self._on_save,
                      **primary_button_kwargs()).pack(side="right", padx=(0, 8))

    def _hex(self) -> str:
        return '#{:02x}{:02x}{:02x}'.format(*self._rgb)

    def _run_nested_dialog(self, dialog_fn):
        """Run a nested native dialog (messagebox/colorchooser) while this window
        holds a grab.

        `self` (a CTkToplevel) holds a grab. Any second dialog that also grabs
        — the color chooser, or a `messagebox` — conflicts with it once the
        nested one closes: Tk stops pumping events to this window until
        something external (e.g. moving it) forces a redraw, which reads as
        the whole app freezing. Releasing our grab first, then restoring it
        and forcing focus back afterwards avoids that; `nudge_redraw` covers
        the separate (but same-looking) Tcl/Tk 8.6.x macOS redraw bug that
        can still leave the window stuck even with the grab handled
        correctly. Every call that pops a second window from inside this
        dialog must go through here rather than calling
        `messagebox`/`colorchooser` directly.
        """
        self.grab_release()
        try:
            return dialog_fn()
        finally:
            self.grab_set()
            self.lift()
            self.focus_force()
            nudge_redraw(self)

    def _pick_color(self):
        _, hex_color = self._run_nested_dialog(
            lambda: colorchooser.askcolor(color=self._hex(), parent=self, title="Wybierz kolor referencyjny"))

        if hex_color:
            self._rgb = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
            self.swatch.configure(fg_color=hex_color)

    def _close(self, result: str):
        """Release the grab before destroying — relying on `destroy()` alone
        to release it has been the source of stuck-grab freezes here before."""
        self.grab_release()
        self.result = result
        self.destroy()

    def _on_delete(self):
        self._close('delete')

    def _on_cancel(self):
        self._close('cancel')

    def _on_save(self):
        label = self.label_var.get().strip()
        if not label:
            self._run_nested_dialog(lambda: messagebox.showerror("Błąd", "Etykieta nie może być pusta.", parent=self))
            return

        if any(p['label'] == label and p is not self.existing_patch for p in self.all_patches):
            self._run_nested_dialog(lambda: messagebox.showerror(
                "Błąd", f"Etykieta „{label}” jest już użyta w innym polu.", parent=self))
            return

        weight_text = self.weight_var.get().strip()
        weight = None
        if weight_text:
            try:
                weight = float(weight_text)
                if weight <= 0:
                    raise ValueError
            except ValueError:
                self._run_nested_dialog(lambda: messagebox.showerror(
                    "Błąd", "Waga musi być liczbą dodatnią (albo zostaw puste pole).", parent=self))
                return

        self.values = {
            'label': label,
            'rgb': list(self._rgb),
            'weight': weight,
            'white_reference': self.white_ref_var.get(),
        }
        self._close('save')