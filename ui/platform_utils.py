"""
Cross-platform helpers for the desktop GUI.

Consolidates the "open this file/folder with whatever the OS considers
default" logic that `gui.py` previously duplicated for each of
macOS/Windows/Linux in several different button handlers, plus the native
file-dialog/messagebox wrappers every caller should use instead of calling
`tkinter.filedialog`/`messagebox`/`colorchooser` directly (see `nudge_redraw`).
"""
import logging
import os
import subprocess
import sys
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox
from typing import Union

logger = logging.getLogger(__name__)


def open_path(path: Union[str, Path]) -> None:
    """Open a file or folder with the OS's default application/file manager.

    Args:
        path: file or folder to open. Callers are expected to check it
            exists and show their own error dialog if not — this function
            only handles *how* to open a path, not user-facing validation.
    """
    path = str(path)

    if sys.platform == 'win32':
        os.startfile(path)  # noqa: not available on non-Windows, guarded by the platform check above
    elif sys.platform == 'darwin':
        subprocess.run(['open', path], check=False)
    else:
        subprocess.run(['xdg-open', path], check=False)


def nudge_redraw(window) -> None:
    """Force the window to redraw/re-accept input after something that can
    leave it stuck.

    Tcl/Tk 8.6.12 on macOS (still what the python.org installers bundled for
    a long stretch — check with `tk.call('info', 'patchlevel')`) has a known
    bug where a window stops responding to clicks after a native modal
    (file dialog, color picker, message box) closes, or sometimes after a
    CTkTabview tab switch — until some OS-level window event (moving it,
    resizing it) forces a redraw. Fixed upstream in Tcl/Tk 8.6.13+; this is
    a mitigation for anyone still on an older bundled one.

    Three things matter for this to actually work, not just look like it
    works (an earlier version of this function did only the first and still
    left some users stuck):
      1. Toggling `-topmost` forces the OS-level window event that triggers
         the bug's own re-registration of click handling.
      2. That event has to actually be *processed*, not just scheduled —
         `update_idletasks()` only flushes pending geometry/redraw work, not
         real window-manager events like the one `-topmost` just generated.
         A full `update()` is needed, plus `lift()`/`focus_force()` to make
         sure the window is both frontmost and holds keyboard focus
         afterwards.
      3. Running all of that synchronously, inside the same callback that
         just closed the dialog or switched the tab, can race macOS's own
         window-manager handling of that same event. Deferring one tick via
         `after()` lets that settle first.

    Args:
        window: the Tk/CTk window to nudge (the main root, or a CTkToplevel
            dialog — whichever one the user is about to interact with next).
    """
    if sys.platform != 'darwin':
        return

    def _do_nudge():
        try:
            window.attributes('-topmost', True)
            window.attributes('-topmost', False)
            window.lift()
            window.focus_force()
            window.update()
        except Exception:
            logger.debug("nudge_redraw failed (window may already be gone)", exc_info=True)

    try:
        window.after(50, _do_nudge)
    except Exception:
        logger.debug("nudge_redraw scheduling failed (window may already be gone)", exc_info=True)


def ask_directory(window, **kwargs):
    """`filedialog.askdirectory`, followed by `nudge_redraw(window)`."""
    result = filedialog.askdirectory(**kwargs)
    nudge_redraw(window)
    return result


def ask_open_filename(window, **kwargs):
    """`filedialog.askopenfilename`, followed by `nudge_redraw(window)`."""
    result = filedialog.askopenfilename(**kwargs)
    nudge_redraw(window)
    return result


def ask_save_filename(window, **kwargs):
    """`filedialog.asksaveasfilename`, followed by `nudge_redraw(window)`."""
    result = filedialog.asksaveasfilename(**kwargs)
    nudge_redraw(window)
    return result


def ask_color(window, **kwargs):
    """`colorchooser.askcolor`, followed by `nudge_redraw(window)`."""
    result = colorchooser.askcolor(**kwargs)
    nudge_redraw(window)
    return result


def show_info(window, title, message, **kwargs) -> None:
    """`messagebox.showinfo`, followed by `nudge_redraw(window)`."""
    messagebox.showinfo(title, message, **kwargs)
    nudge_redraw(window)


def show_warning(window, title, message, **kwargs) -> None:
    """`messagebox.showwarning`, followed by `nudge_redraw(window)`."""
    messagebox.showwarning(title, message, **kwargs)
    nudge_redraw(window)


def show_error(window, title, message, **kwargs) -> None:
    """`messagebox.showerror`, followed by `nudge_redraw(window)`."""
    messagebox.showerror(title, message, **kwargs)
    nudge_redraw(window)


def ask_yes_no(window, title, message, **kwargs) -> bool:
    """`messagebox.askyesno`, followed by `nudge_redraw(window)`."""
    result = messagebox.askyesno(title, message, **kwargs)
    nudge_redraw(window)
    return result
