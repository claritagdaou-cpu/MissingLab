
"""CustomTkinter desktop user interface for MissingLab v0.1.0."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from missinglab.core.analyzer import (
    column_missingness,
    summarize_dataset,
    missingness_matrix,
)
from missinglab.core.mcar import run_mcar_test
from missinglab.core.patterns import (
    simulate_missingness,
    simulate_missingness_by_employment,
    simulate_missingness_conditional,
    compare_missingness_patterns,
)
from missinglab.io.loader import load_csv


class MissingLabApp(ctk.CTk):

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.title("MissingLab | Data Quality Workbench")
        self.geometry("1100x950")
        self.minsize(850, 700)

        self._pool = ThreadPoolExecutor(max_workers=1)
        self._active_future = None
        self._mcar_future = None
        self._simulation_future = None
        self._closing = False

        self.current_df = None
        self.current_matrix = None
        self.simulation_comparison = None

        self.protocol("WM_DELETE_WINDOW", self._close)

        self._build_ui()

    # ---------------------------------------------------------
    # MAIN INTERFACE
    # ---------------------------------------------------------

    def _build_ui(self) -> None:

        header = ctk.CTkFrame(
            self,
            corner_radius=0,
            fg_color="#27314C"
        )
        header.pack(fill="x")

        ctk.CTkLabel(
            header,
            text="MissingLab",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color="white"
        ).pack(side="left", padx=25, pady=18)

        ctk.CTkLabel(
            header,
            text="CSV Explorer  •  v0.1.0",
            text_color="#F7C9E1"
        ).pack(side="left", padx=8)

        self.import_button = ctk.CTkButton(
            header,
            text="Import CSV",
            fg_color="#C94F89",
            hover_color="#A63871",
            command=self._choose_file
        )
        self.import_button.pack(side="right", padx=25)

        container = ctk.CTkScrollableFrame(self)
        container.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=16
        )

        self.source_label = ctk.CTkLabel(
            container,
            text="No file loaded. Click Import CSV to begin.",
            anchor="w",
            wraplength=900
        )
        self.source_label.pack(fill="x", pady=(0, 10))

        # Dataset summary cards
        cards = ctk.CTkFrame(
            container,
            fg_color="transparent"
        )
        cards.pack(fill="x", pady=6)

        self.metrics = {}

        metric_items = [
            ("rows", "Rows"),
            ("columns", "Columns"),
            ("missing", "Missing cells"),
            ("percent", "Missing %")
        ]

        for key, title in metric_items:

            panel = ctk.CTkFrame(cards)
            panel.pack(
                side="left",
                expand=True,
                fill="x",
                padx=4
            )

            ctk.CTkLabel(
                panel,
                text=title
            ).pack(pady=(12, 2))

            value_label = ctk.CTkLabel(
                panel,
                text="—",
                font=ctk.CTkFont(
                    size=22,
                    weight="bold"
                )
            )
            value_label.pack(pady=(0, 14))

            self.metrics[key] = value_label

        # Missingness chart
        ctk.CTkLabel(
            container,
            text="Missing values by column",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w"
        ).pack(fill="x", pady=(12, 0))

        self.plot_frame = ctk.CTkFrame(
            container,
            height=260
        )
        self.plot_frame.pack(
            fill="both",
            expand=True,
            pady=8
        )
        self.plot_frame.pack_propagate(False)

        self.placeholder = ctk.CTkLabel(
            self.plot_frame,
            text="A column-level chart will appear here after import."
        )
        self.placeholder.pack(expand=True)

        self.canvas = None

        # Missingness heatmap
        self.heatmap_frame = ctk.CTkFrame(container)
        self.heatmap_frame.pack(
            fill="both",
            expand=True,
            pady=10
        )

        self.heatmap_title = ctk.CTkLabel(
            self.heatmap_frame,
            text="Missingness Heatmap",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.heatmap_title.pack(pady=8)

        self.heatmap_canvas = None

        self.heatmap_option = ctk.CTkSegmentedButton(
            self.heatmap_frame,
            values=["First 50 rows", "All rows"],
            command=self._update_heatmap_view
        )
        self.heatmap_option.set("First 50 rows")
        self.heatmap_option.pack(pady=8)

        self.heatmap_label = ctk.CTkLabel(
            self.heatmap_frame,
            text="The heatmap will appear after importing a dataset."
        )
        self.heatmap_label.pack(pady=10)

        # Little's MCAR test
        self._build_mcar_section(container)

        # Missingness simulation
        self._build_simulation_section(container)

        # Column summary
        ctk.CTkLabel(
            container,
            text="Column summary",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w"
        ).pack(fill="x", pady=(8, 5))

        self.table = ttk.Treeview(
            container,
            columns=("column", "dtype", "count", "pct"),
            show="headings",
            height=9
        )

        for ident, title, width in [
            ("column", "Column", 240),
            ("dtype", "Data type", 120),
            ("count", "Missing count", 135),
            ("pct", "Missing %", 120)
        ]:
            self.table.heading(ident, text=title)
            self.table.column(
                ident,
                width=width,
                stretch=True
            )

        self.table.pack(fill="x", pady=(0, 10))

        self.status_label = ctk.CTkLabel(
            container,
            text="Ready",
            anchor="w"
        )
        self.status_label.pack(fill="x")

    # ---------------------------------------------------------
    # LITTLE'S MCAR TEST SECTION
    # ---------------------------------------------------------

    def _build_mcar_section(self, container) -> None:

        self.mcar_frame = ctk.CTkFrame(container)
        self.mcar_frame.pack(fill="x", pady=10)

        ctk.CTkLabel(
            self.mcar_frame,
            text="Little's MCAR Test",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(anchor="w", padx=12, pady=(12, 5))

        self.mcar_button = ctk.CTkButton(
            self.mcar_frame,
            text="Run Little's MCAR Test",
            command=self._run_mcar
        )
        self.mcar_button.pack(
            anchor="w",
            padx=12,
            pady=8
        )

        self.mcar_result_label = ctk.CTkLabel(
            self.mcar_frame,
            text="Import a dataset to run the test.",
            anchor="w",
            justify="left"
        )
        self.mcar_result_label.pack(
            fill="x",
            padx=12,
            pady=(5, 12)
        )

    # ---------------------------------------------------------
    # MISSINGNESS SIMULATION SECTION
    # ---------------------------------------------------------

    def _build_simulation_section(self, container) -> None:

        self.simulation_frame = ctk.CTkFrame(container)
        self.simulation_frame.pack(
            fill="x",
            pady=10
        )

        ctk.CTkLabel(
            self.simulation_frame,
            text="Missingness Simulation",
            font=ctk.CTkFont(size=18, weight="bold")
        ).pack(
            anchor="w",
            padx=12,
            pady=(12, 5)
        )

        ctk.CTkLabel(
            self.simulation_frame,
            text=(
                "Generate missing values on complete rows and compare "
                "the simulated data with the original dataset."
            ),
            anchor="w",
            wraplength=900,
            justify="left"
        ).pack(
            fill="x",
            padx=12,
            pady=5
        )

        # Simulation method
        ctk.CTkLabel(
            self.simulation_frame,
            text="Simulation method:"
        ).pack(
            anchor="w",
            padx=12,
            pady=(8, 2)
        )

        self.simulation_method = ctk.CTkOptionMenu(
            self.simulation_frame,
            values=[
                "Baseline",
                "Employment-based",
                "Random Forest"
            ],
            command=self._update_predictor_options
        )
        self.simulation_method.pack(
            anchor="w",
            padx=12,
            pady=5
        )
        self.simulation_method.set("Baseline")

        # Number of rows
        ctk.CTkLabel(
            self.simulation_frame,
            text="Number of rows to simulate (leave empty for default):"
        ).pack(
            anchor="w",
            padx=12,
            pady=(8, 2)
        )

        self.simulation_rows_entry = ctk.CTkEntry(
            self.simulation_frame,
            placeholder_text="Default: number of complete rows"
        )
        self.simulation_rows_entry.pack(
            anchor="w",
            padx=12,
            pady=5
        )

        # Predictor selection
        self.predictor_title = ctk.CTkLabel(
            self.simulation_frame,
            text="Random Forest predictor variables:"
        )
        self.predictor_title.pack(
            anchor="w",
            padx=12,
            pady=(10, 2)
        )

        self.predictor_frame = ctk.CTkFrame(
            self.simulation_frame,
            fg_color="transparent"
        )
        self.predictor_frame.pack(
            fill="x",
            padx=12,
            pady=5
        )

        self.predictor_variables = {}
        self.predictor_checkboxes = {}

        self.predictor_title.pack_forget()

        # Run simulation
        self.simulation_button = ctk.CTkButton(
            self.simulation_frame,
            text="Run Simulation",
            command=self._run_simulation
        )
        self.simulation_button.pack(
            anchor="w",
            padx=12,
            pady=10
        )

        # Simulation results
        self.simulation_result_label = ctk.CTkLabel(
            self.simulation_frame,
            text="Import a dataset to begin simulation.",
            anchor="w",
            justify="left",
            wraplength=950
        )
        self.simulation_result_label.pack(
            fill="x",
            padx=12,
            pady=8
        )

        # Column comparison table
        ctk.CTkLabel(
            self.simulation_frame,
            text="Original vs simulated missingness",
            font=ctk.CTkFont(size=15, weight="bold")
        ).pack(
            anchor="w",
            padx=12,
            pady=(8, 5)
        )

        self.simulation_table = ttk.Treeview(
            self.simulation_frame,
            columns=(
                "column",
                "original",
                "simulated",
                "difference"
            ),
            show="headings",
            height=6
        )

        simulation_columns = [
            ("column", "Column", 200),
            ("original", "Original missing %", 150),
            ("simulated", "Simulated missing %", 160),
            ("difference", "Difference (pp)", 140)
        ]

        for ident, title, width in simulation_columns:
            self.simulation_table.heading(
                ident,
                text=title
            )
            self.simulation_table.column(
                ident,
                width=width,
                stretch=True
            )

        self.simulation_table.pack(
            fill="x",
            padx=12,
            pady=5
        )

        self.export_simulation_button = ctk.CTkButton(
            self.simulation_frame,
            text="Export Comparison CSV",
            command=self._export_simulation_results,
            state="disabled"
        )
        self.export_simulation_button.pack(
            anchor="w",
            padx=12,
            pady=(8, 12)
        )

    def _update_predictor_options(self, selected_method=None) -> None:

        if not hasattr(self, "current_df") or self.current_df is None:
            return

        method = self.simulation_method.get()

        if method != "Random Forest":
            self.predictor_title.pack_forget()
            self.predictor_frame.pack_forget()
            return

        self.predictor_title.pack(
            anchor="w",
            padx=12,
            pady=(10, 2)
        )
        self.predictor_frame.pack(
            fill="x",
            padx=12,
            pady=5
        )

        # Remove old predictor checkboxes
        for widget in self.predictor_frame.winfo_children():
            widget.destroy()

        self.predictor_variables.clear()
        self.predictor_checkboxes.clear()

        for column in self.current_df.columns:

            variable = tk.BooleanVar(value=False)

            checkbox = ctk.CTkCheckBox(
                self.predictor_frame,
                text=str(column),
                variable=variable
            )
            checkbox.pack(
                anchor="w",
                padx=5,
                pady=3
            )

            self.predictor_variables[column] = variable
            self.predictor_checkboxes[column] = checkbox

        # Employment is the predictor used in our current validation.
        if "employment" in self.current_df.columns:
            self.predictor_variables["employment"].set(True)

    def _operation_running(self) -> bool:
        """Check whether an import, MCAR test, or simulation is running."""

        futures = [
            self._active_future,
            self._mcar_future,
            self._simulation_future
        ]

        return any(
            future is not None and not future.done()
            for future in futures
        )

    # ---------------------------------------------------------
    # CSV IMPORT
    # ---------------------------------------------------------

    def _choose_file(self) -> None:

        filename = filedialog.askopenfilename(
            title="Choose a CSV dataset",
            filetypes=[("CSV files", "*.csv")]
        )

        if not filename:
            return

        if self._operation_running():
            messagebox.showinfo(
                "Please wait",
                "Another operation is currently running."
            )
            return

        self.import_button.configure(state="disabled")
        self.status_label.configure(
            text="Reading CSV in the background..."
        )

        future = self._pool.submit(
            self._analyze,
            filename
        )

        self._active_future = future

        self.after(
            100,
            lambda: self._poll(future, filename)
        )

    @staticmethod
    def _analyze(filename: str):

        df = load_csv(filename)

        return (
            df,
            summarize_dataset(df),
            column_missingness(df),
            missingness_matrix(df)
        )

    def _poll(self, future, filename: str) -> None:

        if self._closing:
            return

        if not future.done():
            self.after(
                100,
                lambda: self._poll(future, filename)
            )
            return

        self.import_button.configure(state="normal")

        try:
            df, summary, columns, matrix = future.result()

            self.current_df = df
            self.current_matrix = matrix

            self.simulation_comparison = None
            self.export_simulation_button.configure(
                state="disabled"
            )

        except Exception as exc:
            self.status_label.configure(
                text="Import failed"
            )
            messagebox.showerror(
                "Could not import CSV",
                str(exc)
            )
            return

        self.source_label.configure(
            text=f"Loaded: {Path(filename).name}"
        )

        metric_values = {
            "rows": f"{summary.rows:,}",
            "columns": str(summary.columns),
            "missing": f"{summary.missing_cells:,}",
            "percent": f"{summary.missing_percent:.2f}%"
        }

        for key, value in metric_values.items():
            self.metrics[key].configure(text=value)

        self.table.delete(
            *self.table.get_children()
        )

        for item in columns.itertuples(index=False):
            self.table.insert(
                "",
                "end",
                values=(
                    item.column,
                    item.dtype,
                    item.missing_count,
                    f"{item.missing_percent:.2f}%"
                )
            )

        self._draw_plot(columns)
        self._update_heatmap_view()

        self.simulation_table.delete(
            *self.simulation_table.get_children()
        )

        self.simulation_result_label.configure(
            text="Choose a simulation method and click Run Simulation."
        )

        self._update_predictor_options()

        self.status_label.configure(
            text="Analysis complete — source CSV was not changed."
        )

    # ---------------------------------------------------------
    # MISSINGNESS CHART
    # ---------------------------------------------------------

    def _draw_plot(self, columns) -> None:

        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None

        if self.placeholder.winfo_exists():
            self.placeholder.destroy()

        top = (
            columns
            .sort_values(
                "missing_percent",
                ascending=False
            )
            .head(15)
            .iloc[::-1]
        )

        figure = Figure(
            figsize=(8, 3.5),
            dpi=100
        )

        ax = figure.add_subplot(111)

        ax.barh(
            top["column"],
            top["missing_percent"],
            color="#C94F89"
        )

        ax.set_xlabel("Missing values (%)")
        ax.set_xlim(0, 100)
        ax.set_title(
            "Up to 15 columns with highest missingness"
        )

        figure.tight_layout()

        self.canvas = FigureCanvasTkAgg(
            figure,
            master=self.plot_frame
        )

        self.canvas.draw()

        self.canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    # ---------------------------------------------------------
    # MISSINGNESS HEATMAP
    # ---------------------------------------------------------

    def _update_heatmap_view(self, choice=None) -> None:

        if self.current_matrix is None:
            return

        if self.heatmap_canvas is not None:
            self.heatmap_canvas.get_tk_widget().destroy()

        if self.heatmap_label.winfo_exists():
            self.heatmap_label.destroy()

        matrix = self.current_matrix

        if self.heatmap_option.get() == "First 50 rows":
            matrix = matrix.head(50)

        figure = Figure(
            figsize=(9, 4),
            dpi=100
        )

        ax = figure.add_subplot(111)

        ax.imshow(
            matrix.astype(int).to_numpy(),
            aspect="auto",
            interpolation="nearest",
            cmap="RdYlGn_r"
        )

        ax.set_title(
            f"Missingness Heatmap — Showing {len(matrix)} of "
            f"{len(self.current_matrix)} rows"
        )

        ax.set_xlabel("Columns")
        ax.set_ylabel("Rows")

        ax.set_xticks(
            range(len(matrix.columns))
        )

        ax.set_xticklabels(
            matrix.columns,
            rotation=45,
            ha="right"
        )

        figure.tight_layout()

        self.heatmap_canvas = FigureCanvasTkAgg(
            figure,
            master=self.heatmap_frame
        )

        self.heatmap_canvas.draw()

        self.heatmap_canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    # ---------------------------------------------------------
    # LITTLE'S MCAR TEST
    # ---------------------------------------------------------

    def _run_mcar(self) -> None:

        if self.current_df is None:
            messagebox.showwarning(
                "No dataset",
                "Please import a dataset first."
            )
            return

        if self._active_future is not None and not self._active_future.done():
            messagebox.showinfo(
                "Please wait",
                "Another operation is currently running."
            )
            return

        self.mcar_button.configure(
            state="disabled"
        )

        self.mcar_result_label.configure(
            text="Running Little's MCAR test..."
        )

        future = self._pool.submit(
            run_mcar_test,
            self.current_df
        )

        self._mcar_future = future

        self.after(
            100,
            lambda: self._poll_mcar(future)
        )

    def _poll_mcar(self, future) -> None:

        if self._closing:
            return

        if not future.done():
            self.after(
                100,
                lambda: self._poll_mcar(future)
            )
            return

        self.mcar_button.configure(
            state="normal"
        )

        try:
            result = future.result()

            included = ", ".join(
                result["included_columns"]
            )

            excluded = ", ".join(
                result["excluded_columns"]
            )

            if not excluded:
                excluded = "None"

            self.mcar_result_label.configure(
                text=(
                    f"P-value: {result['p_value']:.4f}\n"
                    f"Significance level: "
                    f"{result['significance_level']}\n\n"
                    f"Interpretation: "
                    f"{result['interpretation']}\n\n"
                    f"Included columns: {included}\n"
                    f"Excluded columns: {excluded}"
                )
            )

            self.status_label.configure(
                text="Little's MCAR test completed."
            )

        except Exception as exc:
            self.mcar_result_label.configure(
                text=f"MCAR test failed: {exc}"
            )

    # ---------------------------------------------------------
    # RUN MISSINGNESS SIMULATION
    # ---------------------------------------------------------

    @staticmethod
    def _simulate(
        df,
        method,
        n_rows,
        predictor_columns
    ):
        """Run the selected simulation and compare its results."""

        if method == "Baseline":

            simulated_df = simulate_missingness(
                df,
                n_rows=n_rows
            )

        elif method == "Employment-based":

            simulated_df = simulate_missingness_by_employment(
                df,
                n_rows=n_rows
            )

        elif method == "Random Forest":

            simulated_df = simulate_missingness_conditional(
                df,
                predictor_columns=predictor_columns,
                n_rows=n_rows
            )

        else:
            raise ValueError("Unknown simulation method.")

        comparison = compare_missingness_patterns(
            df,
            simulated_df
        )

        return simulated_df, comparison

    def _run_simulation(self) -> None:

        if self.current_df is None:
            messagebox.showwarning(
                "No dataset",
                "Please import a dataset first."
            )
            return

        if self._active_future is not None and not self._active_future.done():
            messagebox.showinfo(
                "Please wait",
                "Another operation is currently running."
            )
            return

        method = self.simulation_method.get()

        # Read the requested number of rows
        rows_text = self.simulation_rows_entry.get().strip()

        if rows_text:
            try:
                n_rows = int(rows_text)

                if n_rows <= 0:
                    raise ValueError

            except ValueError:
                messagebox.showerror(
                    "Invalid number of rows",
                    "Enter a positive whole number."
                )
                return
        else:
            n_rows = None

        # Check method requirements
        predictor_columns = []

        if method == "Employment-based":

            if "employment" not in self.current_df.columns:
                messagebox.showerror(
                    "Missing employment column",
                    "The employment-based method requires a column "
                    "named 'employment'."
                )
                return

        elif method == "Random Forest":

            predictor_columns = [
                column
                for column, variable
                in self.predictor_variables.items()
                if variable.get()
            ]

            if not predictor_columns:
                messagebox.showerror(
                    "No predictors selected",
                    "Select at least one predictor variable."
                )
                return
            if len(predictor_columns) > 1:
                messagebox.showinfo(
                    "Experimental configuration",
                    "Multiple predictors are supported. "
                    "Their performance may vary depending on the dataset."
                )

        self.simulation_button.configure(
            state="disabled"
        )

        self.export_simulation_button.configure(
            state="disabled"
        )

        self.simulation_result_label.configure(
            text="Running simulation. Please wait..."
        )

        self.status_label.configure(
            text="Missingness simulation is running..."
        )

        future = self._pool.submit(
            self._simulate,
            self.current_df.copy(),
            method,
            n_rows,
            predictor_columns
        )

        self._simulation_future = future

        self.after(
            100,
            lambda: self._poll_simulation(future, method)
        )

    def _poll_simulation(self, future, method) -> None:

        if self._closing:
            return

        if not future.done():
            self.after(
                100,
                lambda: self._poll_simulation(future, method)
            )
            return

        self.simulation_button.configure(
            state="normal"
        )

        try:
            simulated_df, comparison = future.result()

        except Exception as exc:
            self.simulation_result_label.configure(
                text=f"Simulation failed: {exc}"
            )

            self.status_label.configure(
                text="Simulation failed."
            )

            messagebox.showerror(
                "Simulation error",
                str(exc)
            )
            return

        self.simulated_df = simulated_df
        self.simulation_comparison = comparison

        # Display overall comparison
        overall = comparison["overall"]

        original_percent = overall[
            "original_missing_percent"
        ]

        simulated_percent = overall[
            "simulated_missing_percent"
        ]

        overall_difference = overall["difference"]

        # Average difference between missingness patterns
        pattern_difference = (
            comparison["patterns"]["difference"].mean()
        )

        co_missingness = comparison["co_missingness"]

        if co_missingness.empty:
            average_co_difference = 0.0
        else:
            average_co_difference = (
                co_missingness["jaccard_difference"].mean()
            )

        self.simulation_result_label.configure(
            text=(
                f"Method: {method}\n"
                f"Original missingness: {original_percent:.2f}%\n"
                f"Simulated missingness: {simulated_percent:.2f}%\n"
                f"Overall difference: {overall_difference:.2f} "
                f"percentage points\n"
                f"Average pattern difference: "
                f"{pattern_difference:.4f}\n"
                f"Average co-missingness difference: "
                f"{average_co_difference:.4f}\n\n"
                f"Simulation completed. The original dataset "
                f"was not modified."
            )
        )

        # Update column comparison table
        self.simulation_table.delete(
            *self.simulation_table.get_children()
        )

        for column, row in comparison["by_column"].iterrows():

            self.simulation_table.insert(
                "",
                "end",
                values=(
                    column,
                    f"{row['original_missing_percent']:.2f}%",
                    f"{row['simulated_missing_percent']:.2f}%",
                    f"{row['difference']:.2f}"
                )
            )

        self.export_simulation_button.configure(
            state="normal"
        )

        self.status_label.configure(
            text="Missingness simulation completed."
        )

    # ---------------------------------------------------------
    # EXPORT SIMULATION COMPARISON
    # ---------------------------------------------------------

    def _export_simulation_results(self) -> None:

        if self.simulation_comparison is None:
            messagebox.showwarning(
                "No results",
                "Run a simulation before exporting results."
            )
            return

        filename = filedialog.asksaveasfilename(
            title="Export simulation comparison",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="missinglab_simulation_comparison.csv"
        )

        if not filename:
            return

        try:
            comparison = self.simulation_comparison

            export_df = (
                comparison["by_column"]
                .reset_index()
                .rename(columns={"index": "column"})
            )

            overall = comparison["overall"]

            export_df["overall_original_missing_percent"] = (
                overall["original_missing_percent"]
            )

            export_df["overall_simulated_missing_percent"] = (
                overall["simulated_missing_percent"]
            )

            export_df["overall_difference"] = (
                overall["difference"]
            )

            export_df.to_csv(
                filename,
                index=False
            )

            messagebox.showinfo(
                "Export successful",
                f"Comparison results saved to:\n{filename}"
            )

        except Exception as exc:
            messagebox.showerror(
                "Export failed",
                str(exc)
            )

    # ---------------------------------------------------------
    # CLOSE APPLICATION
    # ---------------------------------------------------------

    def _close(self) -> None:

        self._closing = True

        self._pool.shutdown(
            wait=False,
            cancel_futures=True
        )

        self.destroy()
