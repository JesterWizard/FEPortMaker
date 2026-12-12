"""A single non-modal, context-sensitive guide for the three editor tabs."""
import tkinter as tk
from tkinter import ttk

from fe_editing import bind_editor
from fe_ui import ACCENT, BG, FG, PANEL, PillButton


TOPICS = {
    "Portrait Maker": [
        ("Light / dark theme",
         "The Light/Dark control at the top-right switches the iOS-style theme instantly "
         "(no restart) and remembers your choice."),
        ("Connect to Gemini",
         "AI editing is optional. Use API key to enter a Google AI Studio key for a project with billing enabled. "
         "The key stays in your user profile. You can also set GEMINI_API_KEY or GOOGLE_API_KEY."),
        ("Prepare the portrait",
         "Open a portrait sheet. Pad to square adds 16 rows to a 128 × 112 sheet. Upload sets the width sent "
         "to the model. At 1024 px, each pixel of a 128 × 128 sheet becomes an 8 × 8 block of the same colour. "
         "Output sets the requested size of the result."),
        ("Describe the edit",
         "Choose Reference for a full-body image and template, or Description for written changes alone. "
         "Use Preview final to check the exact prompt. Enable Custom Engine to keep more than 16 colours."),
        ("Change the expression and head",
         "The Expression tab sends only the portrait. Pick one of 24 presets (or type your own) and set "
         "Turn / Tilt / Chin to move the head, consistently in every frame, before you spend a generation."),
        ("Generate and compare",
         "Each Generate request is a paid API call. Results are saved in History. Hold Compare to see the original, "
         "turn on Frame overlay to check alignment, or double-click an image to zoom."),
        ("Continue in Sprite Cleaner",
         "Send the result to Sprite Cleaner. If the edit lost shading, try Use Original Palette on the fresh render. "
         "You can reopen a result from History without generating again."),
    ],
    "Sprite Cleaner": [
        ("Open a portrait",
         "Drop an image in Sprite Cleaner or press Ctrl+O. The cleaner samples a 128 × 128 grid and crops the bottom 16 rows. "
         "A 128 × 112 sheet fits directly. Watch the live face beside the cleaned sheet."),
        ("Choose a palette",
         "Image Colors samples the portrait. Elibe (FE6/7) and Magvel (FE8) supply outlines and game palettes. "
         "For an AI edit, try Use Original Palette or choose the source sheet with From PNG."),
        ("Refine a region",
         "Choose Hair and click each patch to add it. Ctrl+click removes a patch. Select Eyes when you’re ready "
         "to switch. Adjust Tolerance to control how far each click spreads. Auto-advance is optional. "
         "With it on, Shift+click adds a patch without switching roles."),
        ("Adjust shades",
         "Choose a suggested ramp, try Blade’s hair and skin ramps, or press P to sample colours from another "
         "image. Drag a box to pick several shades. Double-click a role swatch to edit a single colour. "
         "Use − and + to adjust the number of shades."),
        ("Clean stray pixels",
         "The Stray pixels modes remove single-cell specks an AI render leaves behind. Reference (default) "
         "compares against the original portrait the render was made from, so real one-pixel detail the "
         "original had is kept while unsupported specks and small blobs are reverted. Mark stray paints "
         "what is still suspect in magenta."),
        ("Paint pixels directly",
         "Tick Pixel edit and Result becomes the canvas: Paint, Erase, Pick and Fill edit cells directly "
         "in palette colours (undoable, and included in the export). Hide pal 0 makes the background "
         "transparent in the Result view so stray foreground pixels stand out while you clean them."),
        ("Check and export",
         "Review the animation in Preview, then press Ctrl+S in Sprite Cleaner. GBA uses 16 colours including "
         "the background at index 0. Custom Engine allows extra colours and saves RGB above 256. "
         "Save palette… in the Colours menu writes .hex or .gpl files."),
    ],
    "Preview": [
        ("Check the pose",
         "Use cleaner result follows the current project. Open sheet lets you inspect a saved portrait separately. "
         "Select a fixed eye or mouth pose, or play Blink and Talk together."),
        ("Find a flicker",
         "Enable Compare before and after cleanup and Highlight changes. Pause, then step through poses "
         "with Previous and Next. Check the half-blink at high zoom and again at game size."),
        ("Check alignment",
         "Show boxes reveals the eye and mouth positions. Drag a box or adjust its coordinates in 8-pixel tiles. "
         "Auto-detect finds the closest match again."),
        ("Protect a drawn blink",
         "Stabilize around eyes removes stray changes. If a blink looks too strong, switch off Repair weak blinks "
         "and compare. The eye and lip controls work independently."),
        ("Correct individual pixels",
         "Use the cleaner result and select Eyes or Mouth under Paint. Choose a single pose or all frames. "
         "Drag to keep changes, right-drag to remove them, or hold Shift to erase an override. "
         "Return to Sprite Cleaner to save the corrected sheet."),
    ],
    "Shortcuts": [
        ("Sprite Cleaner",
         "Ctrl+O / Ctrl+S\tOpen image / save PNG\n"
         "Ctrl+Z / Ctrl+Y\tUndo / redo\n"
         "Up / Down or 1–9\tSelect a role\n"
         "P / F / G\tPick colours / fit views / toggle grid\n"
         "M / T / O\tAll masks / tint / original image"),
        ("Mouse controls",
         "Wheel\tZoom at the cursor\n"
         "Middle or right drag\tPan, or use Space + left drag\n"
         "Click / Ctrl+click\tAdd to / remove from the active role\n"
         "Alt + click\tRecolour with the active role\n"
         "Ctrl + Alt + click\tRemove a recolour"),
        ("Portrait Maker",
         "Tab / Shift+Tab\tMove between fields\n"
         "Ctrl+A\tSelect field text\n"
         "Right-click\tOpen the editing menu\n"
         "Ctrl+Enter\tGenerate a paid edit"),
        ("Preview",
         "Space\tPlay or pause after clicking the portrait\n"
         "Left / Right\tStep through poses"),
    ],
}


class Guide(tk.Toplevel):
    def __init__(self, root):
        super().__init__(root, name="guide")
        self.withdraw()
        self.transient(root)
        self.title("FEPortMaker help")
        self.configure(bg=BG)
        self.topic = tk.StringVar(self)
        nav = ttk.Frame(self, style="Bar.TFrame")
        nav.pack(fill="x", padx=16, pady=14)
        for column, name in enumerate(TOPICS):
            nav.columnconfigure(column, weight=1)
            ttk.Radiobutton(nav, text=name, value=name, variable=self.topic,
                            style="Toolbutton", command=self.refresh).grid(
                                row=0, column=column, sticky="ew", padx=2)
        footer = ttk.Frame(self, style="Bar.TFrame")
        footer.pack(side="bottom", fill="x", padx=18, pady=12)
        ttk.Label(footer, text="F1 for help   /   Esc to close", style="Status.TLabel").pack(side="left")
        PillButton(footer, text="Close", command=self.destroy).pack(side="right")
        content = ttk.Frame(self)
        content.pack(fill="both", expand=True, padx=18)
        self.text = tk.Text(content, font=("Segoe UI", 11), bg=PANEL, fg=FG, wrap="word",
                            relief="flat", highlightthickness=0, padx=22, pady=14, spacing2=3,
                            selectbackground=ACCENT, selectforeground="white", cursor="arrow")
        scroll = ttk.Scrollbar(content, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("heading", foreground=ACCENT, font=("Segoe UI", 12, "bold"),
                                spacing1=6, spacing3=5)
        self.text.tag_configure("body", spacing3=10)
        self.text.tag_configure("keys", tabs=("145p",), spacing3=5, lmargin2="145p")
        bind_editor(self.text, readonly=True)
        self.bind("<Escape>", lambda _: self.destroy())
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        scale = self.winfo_fpixels("1i") / 96
        minimum = nav.winfo_reqwidth() + 36
        width = min(sw - 32, max(minimum, round(700 * scale)))
        height = min(sh - 100, round(720 * scale))
        self.minsize(min(minimum, width), min(340, height))
        x = root.winfo_rootx() + (root.winfo_width() - width) // 2
        y = root.winfo_rooty() + (root.winfo_height() - height) // 2
        self.geometry(f"{width}x{height}+{max(0, min(sw - width, x))}+{max(0, min(sh - height - 70, y))}")

    def refresh(self):
        text = self.text
        text.configure(state="normal")
        text.delete("1.0", "end")
        for heading, body in TOPICS[self.topic.get()]:
            text.insert("end", heading + "\n", "heading")
            text.insert("end", body + "\n", "keys" if self.topic.get() == "Shortcuts" else "body")
        text.configure(state="disabled")
        text.yview_moveto(0)


def show_guide(root, topic):
    window = root.children.get("guide") or Guide(root)
    window.topic.set(topic)
    window.refresh()
    window.deiconify()
    window.lift()
    window.text.focus_set()
