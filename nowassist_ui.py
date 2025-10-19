import os
import threading
import tempfile
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Import the new modular evaluator
try:
    from nowassist import NowAssistEvaluator
except Exception as e:
    NowAssistEvaluator = None

APP_TITLE = "Now Assist Evaluator — UI"

class EvaluatorApp(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.master = master
        self.master.title(APP_TITLE)
        self.master.geometry("980x760")
        self.grid(sticky="nsew")

        # State
        self.evaluator = None
        self.last_config_path = None

        # Configure layout
        for i in range(3):
            self.columnconfigure(i, weight=1)
        self.rowconfigure(4, weight=1)
        self.rowconfigure(6, weight=1)

        # ====== Row 0: Config + Cases CSV ======
        self._labeled_filepicker(row=0, col=0, label="Config.json", var_name="config_var",
                                 initial="config.json", filetypes=[("JSON", "*.json"), ("All", "*.*")])
        self._labeled_filepicker(row=0, col=1, label="Cases CSV", var_name="cases_var",
                                 initial="cases.csv", filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        self._text_entry(row=0, col=2, label="Output CSV", var_name="outcsv_var", initial="results.csv", with_browse=True,
                         save_dialog=True, filetypes=[("CSV", "*.csv"), ("All", "*.*")])

        # ====== Row 1: Case + Task + Model Tag ======
        self._text_entry(row=1, col=0, label="Case ID", var_name="case_var", initial="")
        self.task_var = tk.StringVar(value="summary")
        task_frame = ttk.LabelFrame(self, text="Task")
        task_frame.grid(row=1, column=1, sticky="nsew", padx=8, pady=6)
        for t in ("summary", "kb", "email"):
            ttk.Radiobutton(task_frame, text=t.upper(), value=t, variable=self.task_var, command=self._on_task_change).pack(side=tk.LEFT, padx=8, pady=4)
        self._text_entry(row=1, col=2, label="SN Model Tag", var_name="model_var", initial="Azure ChatGPT")

        # ====== Row 2-4: AI Response (generated text) ======
        self._text_area(row=2, col_span=3, height=12, label="AI Response", var_name="gen_text")

        # ====== Row 5-6: Email Draft (optional; used only for Task=EMAIL) ======
        self._text_area(row=5, col_span=3, height=10, label="Email Draft (optional; used only for Task=EMAIL)", var_name="draft_text")

        # ====== Row 7: Buttons + Status ======
        btn_frame = ttk.Frame(self)
        btn_frame.grid(row=7, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
        btn_frame.columnconfigure(0, weight=0)
        btn_frame.columnconfigure(1, weight=0)
        btn_frame.columnconfigure(2, weight=1)

        self.run_btn = ttk.Button(btn_frame, text="Run Evaluation", command=self.run)
        self.run_btn.grid(row=0, column=0, padx=(0,8))

        self.progress = ttk.Progressbar(btn_frame, mode="indeterminate")
        self.progress.grid(row=0, column=1, padx=(0,8), sticky="ew")
        self.progress.configure(length=220)

        self.status_var = tk.StringVar(value="Idle")
        self.status_lbl = ttk.Label(btn_frame, textvariable=self.status_var, anchor="w")
        self.status_lbl.grid(row=0, column=2, sticky="ew")

        self._on_task_change()

    # ---------- UI helpers ----------
    def _labeled_filepicker(self, row, col, label, var_name, initial="", filetypes=None):
        frame = ttk.Frame(self)
        frame.grid(row=row, column=col, sticky="nsew", padx=8, pady=6)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text=label).grid(row=0, column=0, sticky="w")
        var = tk.StringVar(value=initial)
        setattr(self, var_name, var)
        entry = ttk.Entry(frame, textvariable=var)
        entry.grid(row=1, column=0, sticky="ew")
        def choose():
            path = filedialog.askopenfilename(title=f"Select {label}", filetypes=filetypes or [("All", "*.*")])
            if path:
                var.set(path)
        ttk.Button(frame, text="Browse", command=choose).grid(row=1, column=1, padx=(6,0))

    def _text_entry(self, row, col, label, var_name, initial="", with_browse=False, save_dialog=False, filetypes=None):
        frame = ttk.Frame(self)
        frame.grid(row=row, column=col, sticky="nsew", padx=8, pady=6)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text=label).grid(row=0, column=0, sticky="w")
        var = tk.StringVar(value=initial)
        setattr(self, var_name, var)
        entry = ttk.Entry(frame, textvariable=var)
        entry.grid(row=1, column=0, sticky="ew")
        if with_browse:
            def choose():
                if save_dialog:
                    path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=filetypes or [("CSV", "*.csv")])
                else:
                    path = filedialog.askopenfilename(filetypes=filetypes or [("All", "*.*")])
                if path:
                    var.set(path)
            ttk.Button(frame, text="Browse", command=choose).grid(row=1, column=1, padx=(6,0))

    def _text_area(self, row, col_span, height, label, var_name):
        frame = ttk.LabelFrame(self, text=label)
        frame.grid(row=row, column=0, columnspan=col_span, sticky="nsew", padx=8, pady=6)
        for i in range(col_span):
            frame.columnconfigure(i, weight=1)
        frame.rowconfigure(0, weight=1)
        text = tk.Text(frame, height=height, wrap="word")
        text.grid(row=0, column=0, columnspan=col_span-1, sticky="nsew")
        sb = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        sb.grid(row=0, column=col_span-1, sticky="ns")
        text.configure(yscrollcommand=sb.set)
        setattr(self, var_name, text)

    # ---------- Logic ----------
    def _on_task_change(self):
        task = self.task_var.get()
        # Enable draft only for email
        state = tk.NORMAL if task == "email" else tk.DISABLED
        try:
            self.draft_text.configure(state=state)
        except Exception:
            pass

    def _ensure_evaluator(self, config_path):
        # Create/refresh evaluator only if config changed
        if self.evaluator is None or self.last_config_path != config_path:
            if NowAssistEvaluator is None:
                raise RuntimeError("nowassist_evaluator.py not found or failed to import.")
            self.evaluator = NowAssistEvaluator(config_path)
            self.last_config_path = config_path
        return self.evaluator

    def run(self):
        # Validate inputs
        config_path = self.config_var.get().strip()
        cases_csv   = self.cases_var.get().strip()
        out_csv     = self.outcsv_var.get().strip()
        case_id     = self.case_var.get().strip()
        task        = self.task_var.get()
        model_tag   = self.model_var.get().strip() or "Azure ChatGPT"
        gen_text    = self.gen_text.get("1.0", tk.END).strip()
        draft_text  = self.draft_text.get("1.0", tk.END).strip()

        if not os.path.isfile(config_path):
            messagebox.showerror(APP_TITLE, "Config file not found.")
            return
        if not os.path.isfile(cases_csv):
            messagebox.showerror(APP_TITLE, "Cases CSV not found.")
            return
        if not case_id:
            messagebox.showerror(APP_TITLE, "Please enter a Case ID.")
            return
        if not gen_text:
            messagebox.showerror(APP_TITLE, "Please paste AI Response text.")
            return
        if task == "email" and not draft_text:
            # Not strictly required (script can use CSV reference), but helpful
            if not messagebox.askyesno(APP_TITLE, "No email draft provided. Continue using CSV reference?"):
                return

        # Ensure output dir exists
        out_dir = os.path.dirname(out_csv)
        if out_dir and not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror(APP_TITLE, f"Cannot create output directory:\n{e}")
                return

        # Run in background to keep UI responsive
        self.progress.start(12)
        self.run_btn.configure(state=tk.DISABLED)
        self.status_var.set("Running evaluation… (downloading models on first run can take a while)")

        def worker():
            try:
                evaluator = self._ensure_evaluator(config_path)

                # Write temp files for generated & draft text (API expects file paths)
                tmp_dir = tempfile.mkdtemp(prefix="nowassist_ui_")
                gen_path = os.path.join(tmp_dir, "generated.txt")
                with open(gen_path, "w", encoding="utf-8") as f:
                    f.write(gen_text)

                draft_path = None
                if task == "email" and draft_text:
                    draft_path = os.path.join(tmp_dir, "draft.txt")
                    with open(draft_path, "w", encoding="utf-8") as f:
                        f.write(draft_text)

                results = evaluator.evaluate(
                    csv_path=cases_csv,
                    case_id=case_id,
                    generated_file=gen_path,
                    task=task,
                    draft_file=draft_path,
                    sn_model_tag=model_tag,
                )

                # Save main + tidy CSVs
                saved_main  = evaluator.save_results(results, out_csv)
                saved_flat  = evaluator.save_results_flat(results, out_csv.replace('.csv', '_flat.csv'))
                saved_tiers = evaluator.save_tiers_long(results, out_csv.replace('.csv', '_tiers.csv'))

                final_cqi = results.get('final_cqi', None)
                conf_lvl  = results.get('confidence_level', 'n/a')
                conf_val  = results.get('evaluation_confidence', 0)

                def on_done_ok():
                    self.progress.stop()
                    self.run_btn.configure(state=tk.NORMAL)
                    self.status_var.set(f"Done. CQI={final_cqi:.4f} | saved: {os.path.basename(saved_main)}") if isinstance(final_cqi, (int,float)) else self.status_var.set("Done.")
                    messagebox.showinfo(APP_TITLE, (
                        f"Run successful!\n\n"
                        f"Case: {case_id}\nTask: {task}\n"
                        f"Final CQI: {final_cqi if not isinstance(final_cqi, float) else f'{final_cqi:.4f}'}\n"
                        f"Confidence: {conf_lvl} ({conf_val:.3f})\n\n"
                        f"Saved:\n- {saved_main}\n- {saved_flat}\n- {saved_tiers}"
                    ))
                self.master.after(0, on_done_ok)

            except Exception as e:
                def on_done_err():
                    self.progress.stop()
                    self.run_btn.configure(state=tk.NORMAL)
                    self.status_var.set("Error")
                    messagebox.showerror(APP_TITLE, f"Evaluation failed:\n{e}")
                self.master.after(0, on_done_err)

        threading.Thread(target=worker, daemon=True).start()


def main():
    root = tk.Tk()
    # Tk theming
    try:
        from tkinter import font as tkfont
        default_font = tkfont.nametofont("TkDefaultFont")
        default_font.configure(size=10)
    except Exception:
        pass

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass

    root.rowconfigure(0, weight=1)
    root.columnconfigure(0, weight=1)

    app = EvaluatorApp(root)
    app.grid(sticky="nsew")

    root.mainloop()


if __name__ == "__main__":
    main()
