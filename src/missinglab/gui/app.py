"""CustomTkinter desktop user interface for MissingLab v0.1.0."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from missinglab.core.analyzer import column_missingness, summarize_dataset
from missinglab.io.loader import load_csv


class MissingLabApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")
        self.title("MissingLab | Data Quality Workbench")
        self.geometry("1050x750")
        self.minsize(820, 620)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._active_future = None
        self._closing = False
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._build_ui()

    def _build_ui(self) -> None:
        header = ctk.CTkFrame(self, corner_radius=0, fg_color="#27314C")
        header.pack(fill="x")
        ctk.CTkLabel(header, text="MissingLab", font=ctk.CTkFont(size=26, weight="bold"), text_color="white").pack(side="left", padx=25, pady=18)
        ctk.CTkLabel(header, text="CSV Explorer  •  v0.1.0", text_color="#F7C9E1").pack(side="left", padx=8)
        self.import_button = ctk.CTkButton(header, text="Import CSV", fg_color="#C94F89", hover_color="#A63871", command=self._choose_file)
        self.import_button.pack(side="right", padx=25)

        container = ctk.CTkScrollableFrame(self)
        container.pack(fill="both", expand=True, padx=20, pady=16)
        self.source_label = ctk.CTkLabel(container, text="No file loaded. Click Import CSV to begin.", anchor="w", wraplength=860)
        self.source_label.pack(fill="x", pady=(0, 10))

        cards = ctk.CTkFrame(container, fg_color="transparent")
        cards.pack(fill="x", pady=6)
        self.metrics = {}
        for key, title in [("rows", "Rows"), ("columns", "Columns"), ("missing", "Missing cells"), ("percent", "Missing %")]:
            panel = ctk.CTkFrame(cards)
            panel.pack(side="left", expand=True, fill="x", padx=4)
            ctk.CTkLabel(panel, text=title).pack(pady=(12, 2))
            value_label = ctk.CTkLabel(panel, text="—", font=ctk.CTkFont(size=22, weight="bold"))
            value_label.pack(pady=(0, 14))
            self.metrics[key] = value_label

        ctk.CTkLabel(container, text="Missing values by column", font=ctk.CTkFont(size=18, weight="bold"), anchor="w").pack(fill="x", pady=(12, 0))
        self.plot_frame = ctk.CTkFrame(container, height=260)
        self.plot_frame.pack(fill="both", expand=True, pady=8)
        self.plot_frame.pack_propagate(False)
        self.placeholder = ctk.CTkLabel(self.plot_frame, text="A column-level chart will appear here after import.")
        self.placeholder.pack(expand=True)
        self.canvas = None

        ctk.CTkLabel(container, text="Column summary", font=ctk.CTkFont(size=18, weight="bold"), anchor="w").pack(fill="x", pady=(8, 5))
        self.table = ttk.Treeview(container, columns=("column", "dtype", "count", "pct"), show="headings", height=9)
        for ident, title, width in [("column", "Column", 240), ("dtype", "Data type", 120), ("count", "Missing count", 135), ("pct", "Missing %", 120)]:
            self.table.heading(ident, text=title)
            self.table.column(ident, width=width, stretch=True)
        self.table.pack(fill="x", pady=(0, 10))
        self.status_label = ctk.CTkLabel(container, text="Ready", anchor="w")
        self.status_label.pack(fill="x")

    def _choose_file(self) -> None:
        filename = filedialog.askopenfilename(title="Choose a CSV dataset", filetypes=[("CSV files", "*.csv")])
        if not filename:
            return
        if self._active_future is not None and not self._active_future.done():
            return
        self.import_button.configure(state="disabled")
        self.status_label.configure(text="Reading CSV in the background…")
        future = self._pool.submit(self._analyze, filename)
        self._active_future = future
        self.after(100, lambda: self._poll(future, filename))

    @staticmethod
    def _analyze(filename: str):
        df = load_csv(filename)
        return summarize_dataset(df), column_missingness(df)

    def _poll(self, future, filename: str) -> None:
        if self._closing:
            return
        if not future.done():
            self.after(100, lambda: self._poll(future, filename))
            return
        self.import_button.configure(state="normal")
        try:
            summary, columns = future.result()
        except Exception as exc:
            self.status_label.configure(text="Import failed")
            messagebox.showerror("Could not import CSV", str(exc))
            return
        self.source_label.configure(text=f"Loaded: {Path(filename).name}")
        for key, value in {
            "rows": f"{summary.rows:,}", "columns": str(summary.columns),
            "missing": f"{summary.missing_cells:,}", "percent": f"{summary.missing_percent:.2f}%",
        }.items():
            self.metrics[key].configure(text=value)
        self.table.delete(*self.table.get_children())
        for item in columns.itertuples(index=False):
            self.table.insert("", "end", values=(item.column, item.dtype, item.missing_count, f"{item.missing_percent:.2f}%"))
        self._draw_plot(columns)
        self.status_label.configure(text="Analysis complete — source CSV was not changed.")

    def _draw_plot(self, columns) -> None:
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        if self.placeholder.winfo_exists():
            self.placeholder.destroy()
        top = columns.sort_values("missing_percent", ascending=False).head(15).iloc[::-1]
        figure = Figure(figsize=(8, 3.5), dpi=100)
        ax = figure.add_subplot(111)
        ax.barh(top["column"], top["missing_percent"], color="#C94F89")
        ax.set_xlabel("Missing values (%)")
        ax.set_xlim(0, 100)
        ax.set_title("Up to 15 columns with highest missingness")
        figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _close(self) -> None:
        self._closing = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.destroy()
