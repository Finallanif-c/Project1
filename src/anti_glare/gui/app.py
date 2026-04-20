from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from anti_glare.gui.tasks import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_WORKFLOW_CONFIG,
    TASK_DEFINITIONS,
    TASK_GROUPS,
    VALID_LOG_LEVELS,
    ValidationError,
    build_subprocess_command,
    default_values_for_task,
    task_keys,
)


def _is_project_root(path: Path) -> bool:
    return (path / "src" / "anti_glare" / "cli.py").exists() and (path / "configs").is_dir()


def _project_root() -> Path:
    candidates: list[Path] = []
    current = Path(__file__).resolve()
    candidates.extend(current.parents)
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _is_project_root(resolved):
            return resolved
    return cwd


class AntiGlareWorkbench(ttk.Frame):
    def __init__(
        self,
        master: tk.Misc,
        default_workflow_config: str = DEFAULT_WORKFLOW_CONFIG,
        default_log_level: str = DEFAULT_LOG_LEVEL,
    ) -> None:
        super().__init__(master, padding=12)
        self.master = master
        self.project_root = _project_root()
        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        self.active_process: subprocess.Popen[str] | None = None
        self.process_done_announced = False
        self.reader_threads: list[threading.Thread] = []

        self.python_var = tk.StringVar(value=sys.executable or "python")
        self.workflow_var = tk.StringVar(value=self._default_workflow_value(default_workflow_config))
        self.log_level_var = tk.StringVar(value=self._normalize_level(default_log_level))

        self.selected_task_var = tk.StringVar(value="")
        self.command_preview_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="就绪")

        self.field_vars: dict[str, tk.Variable] = {}
        self.help_var = tk.StringVar(value="")

        self.task_tree: ttk.Treeview
        self.form_frame: ttk.Frame
        self.log_text: scrolledtext.ScrolledText
        self.run_button: ttk.Button
        self.stop_button: ttk.Button

        self._build_ui()
        self._populate_task_tree()
        self._ensure_initial_selection()
        self._set_running_state(False)
        self.after(120, self._pump_events)

    @staticmethod
    def _normalize_level(level: str) -> str:
        normalized = (level or DEFAULT_LOG_LEVEL).strip().upper()
        return normalized if normalized in VALID_LOG_LEVELS else DEFAULT_LOG_LEVEL

    def _resolve_project_path(self, raw_path: str | Path) -> Path:
        path = Path(str(raw_path)).expanduser()
        if not path.is_absolute():
            path = (self.project_root / path).resolve()
        return path

    def _resolved_workflow_path(self) -> Path:
        raw = self.workflow_var.get().strip()
        target = raw or DEFAULT_WORKFLOW_CONFIG
        return self._resolve_project_path(target)

    def _default_workflow_value(self, configured_path: str) -> str:
        candidate = self._resolve_project_path(configured_path)
        if candidate.exists():
            return str(candidate)
        return configured_path

    def _build_ui(self) -> None:
        self.master.title("Anti-Glare Workbench")
        self.master.geometry("1320x860")
        self.master.minsize(1080, 720)
        self.master.protocol("WM_DELETE_WINDOW", self._on_close)

        self.grid(row=0, column=0, sticky="nsew")
        self.master.grid_rowconfigure(0, weight=1)
        self.master.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._build_global_section()
        self._build_action_section()
        self._build_main_section()

    def _build_global_section(self) -> None:
        frame = ttk.LabelFrame(self, text="全局配置", padding=10)
        frame.grid(row=0, column=0, sticky="ew")
        frame.grid_columnconfigure(1, weight=1)

        ttk.Label(frame, text="Python 解释器").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(frame, textvariable=self.python_var).grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Button(frame, text="浏览", command=self._choose_python).grid(row=0, column=2, padx=(8, 0), pady=4)

        ttk.Label(frame, text="工作流配置").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(frame, textvariable=self.workflow_var).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(frame, text="浏览", command=self._choose_workflow).grid(row=1, column=2, padx=(8, 0), pady=4)

        ttk.Label(frame, text="日志级别").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=4)
        level_combo = ttk.Combobox(
            frame,
            textvariable=self.log_level_var,
            values=VALID_LOG_LEVELS,
            state="readonly",
            width=16,
        )
        level_combo.grid(row=2, column=1, sticky="w", pady=4)
        ttk.Label(frame, text=f"项目目录: {self.project_root}").grid(
            row=2,
            column=2,
            sticky="e",
            pady=4,
            padx=(8, 0),
        )

        self.python_var.trace_add("write", lambda *_: self._refresh_command_preview())
        self.workflow_var.trace_add("write", lambda *_: self._refresh_command_preview())
        self.log_level_var.trace_add("write", lambda *_: self._refresh_command_preview())

    def _build_action_section(self) -> None:
        frame = ttk.Frame(self)
        frame.grid(row=1, column=0, sticky="ew", pady=(10, 8))
        frame.grid_columnconfigure(1, weight=1)

        self.run_button = ttk.Button(frame, text="运行任务", command=self._run_task)
        self.run_button.grid(row=0, column=0, sticky="w")

        self.stop_button = ttk.Button(frame, text="停止任务", command=self._stop_task)
        self.stop_button.grid(row=0, column=1, sticky="w", padx=(8, 0))

        ttk.Button(frame, text="清空日志", command=self._clear_log).grid(row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Label(frame, textvariable=self.status_var).grid(row=0, column=3, sticky="e")

    def _build_main_section(self) -> None:
        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.grid(row=2, column=0, sticky="nsew")

        left = ttk.Frame(paned, padding=(0, 0, 8, 0))
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        ttk.Label(left, text="任务列表").grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.task_tree = ttk.Treeview(left, show="tree", selectmode="browse")
        self.task_tree.grid(row=1, column=0, sticky="nsew")
        self.task_tree.bind("<<TreeviewSelect>>", self._on_task_tree_selected)
        paned.add(left, weight=1)

        right = ttk.Panedwindow(paned, orient=tk.VERTICAL)
        paned.add(right, weight=3)

        task_frame = ttk.LabelFrame(right, text="任务参数", padding=10)
        task_frame.grid_columnconfigure(0, weight=1)
        task_frame.grid_rowconfigure(1, weight=1)
        ttk.Label(task_frame, textvariable=self.help_var, foreground="#374151").grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 8),
        )

        self.form_frame = ttk.Frame(task_frame)
        self.form_frame.grid(row=1, column=0, sticky="nsew")
        self.form_frame.grid_columnconfigure(1, weight=1)

        preview_frame = ttk.LabelFrame(task_frame, text="命令预览", padding=8)
        preview_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        preview_frame.grid_columnconfigure(0, weight=1)
        ttk.Entry(preview_frame, textvariable=self.command_preview_var, state="readonly").grid(
            row=0,
            column=0,
            sticky="ew",
        )

        right.add(task_frame, weight=2)

        log_frame = ttk.LabelFrame(right, text="实时日志", padding=8)
        log_frame.grid_rowconfigure(0, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, height=12)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.configure(state=tk.DISABLED)
        self.log_text.tag_configure("stderr", foreground="#B42318")
        self.log_text.tag_configure("system", foreground="#475467")
        self.log_text.tag_configure("stdout", foreground="#101828")
        right.add(log_frame, weight=1)

    def _populate_task_tree(self) -> None:
        by_group: dict[str, list[str]] = {group: [] for group in TASK_GROUPS}
        for key in task_keys():
            by_group.setdefault(TASK_DEFINITIONS[key].group, []).append(key)

        for group in TASK_GROUPS:
            parent = self.task_tree.insert("", tk.END, iid=f"group::{group}", text=group, open=True)
            for key in by_group.get(group, []):
                self.task_tree.insert(parent, tk.END, iid=f"task::{key}", text=TASK_DEFINITIONS[key].title)

    def _ensure_initial_selection(self) -> None:
        keys = task_keys()
        if not keys:
            return
        first = f"task::{keys[0]}"
        self.task_tree.selection_set(first)
        self.task_tree.focus(first)
        self._set_selected_task(keys[0])

    def _on_task_tree_selected(self, _event: tk.Event[tk.Misc]) -> None:
        selected = self.task_tree.selection()
        if not selected:
            return
        iid = selected[0]
        if iid.startswith("task::"):
            self._set_selected_task(iid.split("::", 1)[1])

    def _set_selected_task(self, task_key: str) -> None:
        if task_key not in TASK_DEFINITIONS:
            return
        self.selected_task_var.set(task_key)
        self.help_var.set(TASK_DEFINITIONS[task_key].summary)
        self._build_form(task_key)
        self._refresh_command_preview()

    def _build_form(self, task_key: str) -> None:
        for child in self.form_frame.winfo_children():
            child.destroy()
        self.field_vars.clear()

        definition = TASK_DEFINITIONS[task_key]
        defaults = default_values_for_task(task_key)

        if not definition.fields:
            ttk.Label(self.form_frame, text="该任务不需要额外参数。").grid(row=0, column=0, sticky="w")
            return

        for row_idx, field_item in enumerate(definition.fields):
            label = field_item.label + (" *" if field_item.required else "")
            ttk.Label(self.form_frame, text=label).grid(
                row=row_idx * 2,
                column=0,
                sticky="w",
                padx=(0, 8),
                pady=(0, 2),
            )
            widget_container = ttk.Frame(self.form_frame)
            widget_container.grid(row=row_idx * 2, column=1, sticky="ew")
            widget_container.grid_columnconfigure(0, weight=1)

            variable: tk.Variable
            if field_item.kind == "bool":
                variable = tk.BooleanVar(value=bool(defaults[field_item.key]))
                ttk.Checkbutton(widget_container, variable=variable).grid(row=0, column=0, sticky="w")
            elif field_item.kind == "choice":
                variable = tk.StringVar(value=str(defaults[field_item.key]))
                ttk.Combobox(
                    widget_container,
                    textvariable=variable,
                    values=field_item.options,
                    state="readonly",
                ).grid(row=0, column=0, sticky="ew")
            else:
                variable = tk.StringVar(value=str(defaults[field_item.key]))
                ttk.Entry(widget_container, textvariable=variable).grid(row=0, column=0, sticky="ew")
                if field_item.kind == "path":
                    ttk.Button(
                        widget_container,
                        text="浏览",
                        command=lambda key=field_item.key, mode=field_item.path_mode: self._choose_path_field(key, mode),
                    ).grid(row=0, column=1, padx=(8, 0))

            self.field_vars[field_item.key] = variable
            variable.trace_add("write", lambda *_: self._refresh_command_preview())

            help_text = field_item.help_text.strip()
            if help_text:
                ttk.Label(self.form_frame, text=help_text, foreground="#667085").grid(
                    row=row_idx * 2 + 1,
                    column=1,
                    sticky="w",
                    pady=(0, 6),
                )

    def _collect_field_values(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for key, variable in self.field_vars.items():
            if isinstance(variable, tk.BooleanVar):
                values[key] = bool(variable.get())
            else:
                values[key] = str(variable.get()).strip()
        return values

    def _refresh_command_preview(self) -> None:
        task_key = self.selected_task_var.get()
        if not task_key:
            self.command_preview_var.set("")
            return
        try:
            cmd = build_subprocess_command(
                python_executable=self.python_var.get(),
                task_key=task_key,
                values=self._collect_field_values(),
                workflow_config=str(self._resolved_workflow_path()),
                log_level=self.log_level_var.get(),
            )
            self.command_preview_var.set(subprocess.list2cmdline(cmd))
        except ValidationError as exc:
            self.command_preview_var.set(f"参数校验失败: {exc}")

    def _run_task(self) -> None:
        if self.active_process is not None and self.active_process.poll() is None:
            messagebox.showwarning("任务进行中", "当前已有任务在运行，请先停止或等待结束。")
            return

        task_key = self.selected_task_var.get()
        if not task_key:
            messagebox.showwarning("未选择任务", "请先选择一个任务。")
            return

        try:
            workflow_path = self._resolved_workflow_path()
            if not workflow_path.exists():
                raise ValidationError(f"工作流配置不存在: {workflow_path}")
            preview_command = build_subprocess_command(
                python_executable=self.python_var.get(),
                task_key=task_key,
                values=self._collect_field_values(),
                workflow_config=str(workflow_path),
                log_level=self.log_level_var.get(),
            )
        except ValidationError as exc:
            messagebox.showerror("参数错误", str(exc))
            self.status_var.set(f"参数错误: {exc}")
            return

        command = self._execution_command(preview_command)

        self._append_log("system", f"启动任务: {TASK_DEFINITIONS[task_key].title}")
        self._append_log("system", f"命令: {subprocess.list2cmdline(command)}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        src_path = str(self.project_root / "src")
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src_path if not existing_pythonpath else f"{src_path}{os.pathsep}{existing_pythonpath}"

        try:
            self.active_process = subprocess.Popen(
                command,
                cwd=str(self.project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            messagebox.showerror("启动失败", f"无法启动任务:\n{exc}")
            self.status_var.set(f"启动失败: {exc}")
            return

        self.process_done_announced = False
        self.reader_threads = []
        if self.active_process.stdout is not None:
            stdout_thread = threading.Thread(
                target=self._stream_pipe,
                args=(self.active_process.stdout, "stdout"),
                daemon=True,
            )
            stdout_thread.start()
            self.reader_threads.append(stdout_thread)
        if self.active_process.stderr is not None:
            stderr_thread = threading.Thread(
                target=self._stream_pipe,
                args=(self.active_process.stderr, "stderr"),
                daemon=True,
            )
            stderr_thread.start()
            self.reader_threads.append(stderr_thread)

        self._set_running_state(True)
        self.status_var.set("运行中...")

    def _execution_command(self, preview_command: list[str]) -> list[str]:
        if len(preview_command) >= 4 and preview_command[1:3] == ["-m", "anti_glare.cli"]:
            return [
                preview_command[0],
                str((self.project_root / "main.py").resolve()),
                *preview_command[3:],
            ]
        return preview_command

    def _stop_task(self) -> None:
        if self.active_process is None or self.active_process.poll() is not None:
            self.status_var.set("当前没有运行中的任务。")
            return

        self._append_log("system", "请求停止任务...")
        try:
            self.active_process.terminate()
        except OSError as exc:
            self._append_log("system", f"发送停止信号失败: {exc}")
            return

        self.after(1200, self._force_kill_if_alive)

    def _force_kill_if_alive(self) -> None:
        process = self.active_process
        if process is not None and process.poll() is None:
            self._append_log("system", "任务未在超时内退出，执行强制结束。")
            try:
                process.kill()
            except OSError:
                pass

    def _stream_pipe(self, pipe: Any, stream_name: str) -> None:
        try:
            for raw_line in iter(pipe.readline, ""):
                line = raw_line.rstrip("\r\n")
                if line:
                    self.event_queue.put(("log", (stream_name, line)))
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def _pump_events(self) -> None:
        while True:
            try:
                event_type, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break
            if event_type == "log":
                stream_name, line = payload
                self._append_log(stream_name, line)

        if self.active_process is not None and not self.process_done_announced:
            return_code = self.active_process.poll()
            if return_code is not None:
                self.process_done_announced = True
                if return_code == 0:
                    self._append_log("system", "任务结束，退出码=0")
                    self.status_var.set("任务完成")
                else:
                    self._append_log("system", f"任务异常结束，退出码={return_code}")
                    self.status_var.set(f"任务失败 (exit={return_code})")
                self._set_running_state(False)
                self.active_process = None
                self.reader_threads = []

        self.after(120, self._pump_events)

    def _append_log(self, stream_name: str, text: str) -> None:
        tag = "stdout"
        if stream_name == "stderr":
            tag = "stderr"
        elif stream_name == "system":
            tag = "system"

        formatted = f"[{datetime.now().strftime('%H:%M:%S')}] {text}\n"
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, formatted, tag)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_running_state(self, running: bool) -> None:
        self.run_button.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.stop_button.configure(state=tk.NORMAL if running else tk.DISABLED)

    def _choose_python(self) -> None:
        initial_dir = str(Path(self.python_var.get()).parent) if self.python_var.get() else str(self.project_root)
        selected = filedialog.askopenfilename(title="选择 Python 解释器", initialdir=initial_dir)
        if selected:
            self.python_var.set(selected)

    def _choose_workflow(self) -> None:
        selected = filedialog.askopenfilename(
            title="选择工作流配置",
            initialdir=str(self.project_root),
            filetypes=(("YAML", "*.yaml *.yml"), ("All files", "*.*")),
        )
        if selected:
            self.workflow_var.set(str(Path(selected).resolve()))

    def _choose_path_field(self, key: str, mode: str | None) -> None:
        variable = self.field_vars.get(key)
        current_value = "" if variable is None else str(variable.get())
        initial_dir = str(Path(current_value).parent) if current_value else str(self.project_root)

        if mode == "directory":
            selected = filedialog.askdirectory(title="选择目录", initialdir=initial_dir)
        elif mode == "save_file":
            selected = filedialog.asksaveasfilename(
                title="选择输出文件",
                initialdir=initial_dir,
                defaultextension=".npz",
                filetypes=(("NPZ", "*.npz"), ("All files", "*.*")),
            )
        else:
            selected = filedialog.askopenfilename(title="选择文件", initialdir=initial_dir)

        if selected and variable is not None:
            variable.set(selected)

    def _on_close(self) -> None:
        process = self.active_process
        if process is not None and process.poll() is None:
            should_close = messagebox.askyesno("任务仍在运行", "任务仍在运行，是否停止并退出？")
            if not should_close:
                return
            try:
                process.terminate()
                process.wait(timeout=1.2)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
            except OSError:
                pass
        self.master.destroy()


def _report_tk_exception(_exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
    details = "".join(traceback.format_exception(type(exc_value), exc_value, exc_tb))
    print(details, file=sys.stderr)
    try:
        messagebox.showerror("GUI 错误", f"{exc_value}\n\n详细信息已输出到控制台。")
    except tk.TclError:
        pass


def launch_gui(
    default_workflow_config: str | Path = DEFAULT_WORKFLOW_CONFIG,
    default_log_level: str = DEFAULT_LOG_LEVEL,
) -> None:
    root = tk.Tk()
    root.report_callback_exception = _report_tk_exception
    app = AntiGlareWorkbench(
        master=root,
        default_workflow_config=str(default_workflow_config),
        default_log_level=default_log_level,
    )
    root._anti_glare_app = app  # type: ignore[attr-defined]
    app.pack(fill=tk.BOTH, expand=True)
    root.mainloop()


def main() -> None:
    launch_gui()
