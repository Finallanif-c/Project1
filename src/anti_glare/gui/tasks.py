from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

DEFAULT_WORKFLOW_CONFIG = "configs/simple_workflow.yaml"
DEFAULT_LOG_LEVEL = "INFO"
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ValidationError(ValueError):
    """Raised when a GUI task field contains invalid input."""


@dataclass(frozen=True)
class TaskField:
    key: str
    label: str
    required: bool = False
    kind: str = "text"
    default: Any = ""
    options: tuple[str, ...] = ()
    help_text: str = ""
    path_mode: str | None = None


@dataclass(frozen=True)
class TaskDefinition:
    key: str
    title: str
    group: str
    summary: str
    fields: tuple[TaskField, ...] = field(default_factory=tuple)


TASK_DEFINITIONS: dict[str, TaskDefinition] = {
    "quick_bind": TaskDefinition(
        key="quick_bind",
        title="绑定四路相机",
        group="采集与标定",
        summary="运行相机角色绑定向导。",
    ),
    "quick_preview": TaskDefinition(
        key="quick_preview",
        title="预览四路相机",
        group="采集与标定",
        summary="预览已绑定的四个相机画面。",
    ),
    "quick_record_board": TaskDefinition(
        key="quick_record_board",
        title="采集棋盘图像",
        group="采集与标定",
        summary="采集 face/light 双目棋盘图，用于后续标定。",
        fields=(
            TaskField("side", "侧别", required=True, kind="choice", default="face", options=("face", "light")),
            TaskField("session", "会话名", help_text="可选；为空则自动生成时间戳。"),
            TaskField("duration", "超时秒数", kind="float", help_text="可选；为空表示不限制。"),
            TaskField("exposure", "曝光", kind="float", help_text="可选。"),
            TaskField("backlight", "背光补偿", kind="float", help_text="可选。"),
            TaskField("gain", "增益", kind="float", help_text="可选。"),
        ),
    ),
    "quick_record_unified": TaskDefinition(
        key="quick_record_unified",
        title="采集统一标定线",
        group="采集与标定",
        summary="采集一组四路同步黑线图像。",
        fields=(
            TaskField("label", "线标签", required=True, help_text="如 line1 / line2。"),
            TaskField("session", "会话名", help_text="可选。"),
            TaskField("duration", "超时秒数", kind="float", help_text="可选。"),
            TaskField("face_exposure", "face 曝光", kind="float", help_text="可选。"),
            TaskField("light_exposure", "light 曝光", kind="float", help_text="可选。"),
            TaskField("face_backlight", "face 背光补偿", kind="float", help_text="可选。"),
            TaskField("light_backlight", "light 背光补偿", kind="float", help_text="可选。"),
            TaskField("face_gain", "face 增益", kind="float", help_text="可选。"),
            TaskField("light_gain", "light 增益", kind="float", help_text="可选。"),
        ),
    ),
    "quick_calibrate_side": TaskDefinition(
        key="quick_calibrate_side",
        title="单侧完整标定",
        group="采集与标定",
        summary="执行一侧的 mono + stereo 标定。",
        fields=(
            TaskField("side", "侧别", required=True, kind="choice", default="face", options=("face", "light")),
            TaskField("session", "会话名", help_text="可选；为空则用最新会话。"),
        ),
    ),
    "quick_unify": TaskDefinition(
        key="quick_unify",
        title="求解统一坐标",
        group="采集与标定",
        summary="从已采集黑线序列重建并求解统一变换。",
        fields=(
            TaskField("labels", "标签列表", help_text="可选；逗号分隔，如 line1,line2,line3。"),
            TaskField("preview", "显示预览", kind="bool", default=False),
        ),
    ),
    "quick_set_screen": TaskDefinition(
        key="quick_set_screen",
        title="设置屏幕四角",
        group="运行与调试",
        summary="保存屏幕参数与四角 3D 坐标。",
        fields=(
            TaskField("width_px", "屏宽像素", required=True, kind="int", default=1920),
            TaskField("height_px", "屏高像素", required=True, kind="int", default=1080),
            TaskField("c0", "C0 (x,y,z)", required=True, kind="vec3", default="0,0,0"),
            TaskField("c1", "C1 (x,y,z)", required=True, kind="vec3", default="0.53,0,0"),
            TaskField("c2", "C2 (x,y,z)", required=True, kind="vec3", default="0.53,-0.30,0"),
            TaskField("c3", "C3 (x,y,z)", required=True, kind="vec3", default="0,-0.30,0"),
            TaskField("monitor_index", "显示器索引", kind="int", default=0),
            TaskField("spot_radius_px", "光斑半径(px)", kind="float", default=80.0),
            TaskField("edge_softness_px", "边缘软化(px)", kind="float", default=20.0),
            TaskField("invert_y", "反转Y", kind="bool", default=False),
            TaskField("debug_visualization", "调试可视化", kind="bool", default=True),
        ),
    ),
    "quick_test_side": TaskDefinition(
        key="quick_test_side",
        title="单侧实时测试",
        group="运行与调试",
        summary="验证单侧检测与三角化；若已有统一标定则显示统一坐标。",
        fields=(
            TaskField("side", "侧别", required=True, kind="choice", default="face", options=("face", "light")),
            TaskField("output", "输出NPZ", kind="path", path_mode="save_file", help_text="可选。"),
            TaskField("exposure", "Exposure", kind="float", help_text="可选；当前 side 相机曝光覆盖。"),
            TaskField("backlight", "Backlight", kind="float", help_text="可选；当前 side 相机背光补偿覆盖。"),
        ),
    ),
    "quick_run_live": TaskDefinition(
        key="quick_run_live",
        title="实时主流程",
        group="运行与调试",
        summary="运行完整实时链路。",
        fields=(
            TaskField("face_exposure", "Face Exposure", kind="float", help_text="可选。"),
            TaskField("light_exposure", "Light Exposure", kind="float", help_text="可选。"),
            TaskField("face_backlight", "Face Backlight", kind="float", help_text="可选。"),
            TaskField("light_backlight", "Light Backlight", kind="float", help_text="可选。"),
        ),
    ),
    "quick_run_live_test": TaskDefinition(
        key="quick_run_live_test",
        title="实时遮挡测试",
        group="运行与调试",
        summary="运行实时链路，支持在测试中平移屏幕坐标并保存。",
        fields=(
            TaskField("screen_zoom", "屏幕放大倍数", kind="float", default=2.0, help_text="围绕屏幕中心放大遮挡坐标。"),
            TaskField("face_exposure", "Face Exposure", kind="float", help_text="可选。"),
            TaskField("light_exposure", "Light Exposure", kind="float", help_text="可选。"),
            TaskField("face_backlight", "Face Backlight", kind="float", help_text="可选。"),
            TaskField("light_backlight", "Light Backlight", kind="float", help_text="可选。"),
        ),
    ),
    "quick_demo_recording": TaskDefinition(
        key="quick_demo_recording",
        title="离线回放",
        group="运行与调试",
        summary="用录制视频回放完整链路。",
        fields=(
            TaskField("video_dir", "视频目录", required=True, kind="path", path_mode="directory"),
        ),
    ),
}

TASK_GROUPS: tuple[str, ...] = ("采集与标定", "运行与调试")


def task_keys() -> list[str]:
    return list(TASK_DEFINITIONS.keys())


def default_values_for_task(task_key: str) -> dict[str, Any]:
    task = _get_task(task_key)
    values: dict[str, Any] = {}
    for field_item in task.fields:
        values[field_item.key] = field_item.default
    return values


def build_subprocess_command(
    python_executable: str,
    task_key: str,
    values: Mapping[str, Any],
    workflow_config: str | None = None,
    log_level: str = DEFAULT_LOG_LEVEL,
) -> list[str]:
    python_cmd = (python_executable or "").strip()
    if not python_cmd:
        raise ValidationError("Python 解释器路径不能为空。")

    level = (log_level or DEFAULT_LOG_LEVEL).strip().upper()
    if level not in VALID_LOG_LEVELS:
        raise ValidationError(f"不支持的日志级别: {log_level}")

    workflow = (workflow_config or DEFAULT_WORKFLOW_CONFIG).strip() or DEFAULT_WORKFLOW_CONFIG
    args = build_cli_args(task_key=task_key, values=values, workflow_config=workflow)
    return [python_cmd, "-m", "anti_glare.cli", "--log-level", level, *args]


def build_cli_args(task_key: str, values: Mapping[str, Any], workflow_config: str) -> list[str]:
    _get_task(task_key)
    method = getattr(_TaskArgumentBuilder, task_key, None)
    if method is None:
        raise ValidationError(f"未知任务: {task_key}")
    return method(values, workflow_config)


class _TaskArgumentBuilder:
    @staticmethod
    def quick_bind(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        _ = values
        return ["quick-bind", "--workflow-config", workflow_config]

    @staticmethod
    def quick_preview(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        _ = values
        return ["quick-preview", "--workflow-config", workflow_config]

    @staticmethod
    def quick_record_board(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        side = _required_text(values, "side")
        args = ["quick-record-board", "--workflow-config", workflow_config, "--side", side]
        _append_optional_text(args, values, "session", "--session")
        _append_optional_float(args, values, "duration", "--duration")
        _append_optional_float(args, values, "exposure", "--exposure")
        _append_optional_float(args, values, "backlight", "--backlight")
        _append_optional_float(args, values, "gain", "--gain")
        return args

    @staticmethod
    def quick_record_unified(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        label = _required_text(values, "label")
        args = ["quick-record-unified", "--workflow-config", workflow_config, "--label", label]
        _append_optional_text(args, values, "session", "--session")
        _append_optional_float(args, values, "duration", "--duration")
        _append_optional_float(args, values, "face_exposure", "--face-exposure")
        _append_optional_float(args, values, "light_exposure", "--light-exposure")
        _append_optional_float(args, values, "face_backlight", "--face-backlight")
        _append_optional_float(args, values, "light_backlight", "--light-backlight")
        _append_optional_float(args, values, "face_gain", "--face-gain")
        _append_optional_float(args, values, "light_gain", "--light-gain")
        return args

    @staticmethod
    def quick_calibrate_side(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        side = _required_text(values, "side")
        args = ["quick-calibrate-side", "--workflow-config", workflow_config, "--side", side]
        _append_optional_text(args, values, "session", "--session")
        return args

    @staticmethod
    def quick_unify(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        args = ["quick-unify", "--workflow-config", workflow_config]
        labels = _csv_items(values.get("labels"))
        if labels:
            args.append("--labels")
            args.extend(labels)
        if _optional_bool(values.get("preview"), default=False):
            args.append("--preview")
        return args

    @staticmethod
    def quick_set_screen(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        width_px = _required_int(values, "width_px")
        height_px = _required_int(values, "height_px")
        c0 = _required_vec3(values, "c0")
        c1 = _required_vec3(values, "c1")
        c2 = _required_vec3(values, "c2")
        c3 = _required_vec3(values, "c3")

        monitor_index = _required_int(values, "monitor_index")
        spot_radius = _required_float(values, "spot_radius_px")
        edge_softness = _required_float(values, "edge_softness_px")
        invert_y = _optional_bool(values.get("invert_y"), default=False)
        debug_visualization = _optional_bool(values.get("debug_visualization"), default=True)

        args = [
            "quick-set-screen",
            "--workflow-config",
            workflow_config,
            "--width-px",
            str(width_px),
            "--height-px",
            str(height_px),
            "--c0",
            *_format_vec3(c0),
            "--c1",
            *_format_vec3(c1),
            "--c2",
            *_format_vec3(c2),
            "--c3",
            *_format_vec3(c3),
            "--monitor-index",
            str(monitor_index),
            "--spot-radius-px",
            _format_float(spot_radius),
            "--edge-softness-px",
            _format_float(edge_softness),
        ]
        args.append("--invert-y" if invert_y else "--no-invert-y")
        args.append("--debug-visualization" if debug_visualization else "--no-debug-visualization")
        return args

    @staticmethod
    def quick_test_side(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        side = _required_text(values, "side")
        args = ["quick-test-side", "--workflow-config", workflow_config, "--side", side]
        _append_optional_text(args, values, "output", "--output")
        _append_optional_float(args, values, "exposure", "--exposure")
        _append_optional_float(args, values, "backlight", "--backlight")
        return args

    @staticmethod
    def quick_run_live(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        args = ["quick-run-live", "--workflow-config", workflow_config]
        _append_optional_float(args, values, "face_exposure", "--face-exposure")
        _append_optional_float(args, values, "light_exposure", "--light-exposure")
        _append_optional_float(args, values, "face_backlight", "--face-backlight")
        _append_optional_float(args, values, "light_backlight", "--light-backlight")
        return args

    @staticmethod
    def quick_run_live_test(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        screen_zoom = _required_float(values, "screen_zoom")
        args = [
            "quick-run-live-test",
            "--workflow-config",
            workflow_config,
            "--screen-zoom",
            _format_float(screen_zoom),
        ]
        _append_optional_float(args, values, "face_exposure", "--face-exposure")
        _append_optional_float(args, values, "light_exposure", "--light-exposure")
        _append_optional_float(args, values, "face_backlight", "--face-backlight")
        _append_optional_float(args, values, "light_backlight", "--light-backlight")
        return args

    @staticmethod
    def quick_demo_recording(values: Mapping[str, Any], workflow_config: str) -> list[str]:
        video_dir = _required_text(values, "video_dir")
        return [
            "quick-demo-recording",
            "--workflow-config",
            workflow_config,
            "--video-dir",
            video_dir,
        ]


def _get_task(task_key: str) -> TaskDefinition:
    task = TASK_DEFINITIONS.get(task_key)
    if task is None:
        raise ValidationError(f"未知任务: {task_key}")
    return task


def _required_text(values: Mapping[str, Any], key: str) -> str:
    value = values.get(key)
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValidationError(f"字段 '{key}' 不能为空。")
    return text


def _append_optional_text(args: list[str], values: Mapping[str, Any], key: str, flag: str) -> None:
    value = values.get(key)
    text = "" if value is None else str(value).strip()
    if text:
        args.extend([flag, text])


def _required_int(values: Mapping[str, Any], key: str) -> int:
    text = _required_text(values, key)
    try:
        return int(text)
    except ValueError as exc:  # pragma: no cover - direct validation path
        raise ValidationError(f"字段 '{key}' 必须是整数。") from exc


def _required_float(values: Mapping[str, Any], key: str) -> float:
    text = _required_text(values, key)
    try:
        return float(text)
    except ValueError as exc:  # pragma: no cover - direct validation path
        raise ValidationError(f"字段 '{key}' 必须是数字。") from exc


def _append_optional_float(args: list[str], values: Mapping[str, Any], key: str, flag: str) -> None:
    value = values.get(key)
    text = "" if value is None else str(value).strip()
    if not text:
        return
    try:
        parsed = float(text)
    except ValueError as exc:
        raise ValidationError(f"字段 '{key}' 必须是数字。") from exc
    args.extend([flag, _format_float(parsed)])


def _required_vec3(values: Mapping[str, Any], key: str) -> tuple[float, float, float]:
    text = _required_text(values, key)
    return _parse_vec3(text, key)


def _parse_vec3(text: str, key: str) -> tuple[float, float, float]:
    normalized = text.replace(",", " ")
    parts = [item for item in normalized.split() if item]
    if len(parts) != 3:
        raise ValidationError(f"字段 '{key}' 必须是三个数字，例如 0,0,0。")
    try:
        values = tuple(float(item) for item in parts)
    except ValueError as exc:
        raise ValidationError(f"字段 '{key}' 必须是三个数字，例如 0,0,0。") from exc
    return values[0], values[1], values[2]


def _format_vec3(vec: tuple[float, float, float]) -> tuple[str, str, str]:
    return _format_float(vec[0]), _format_float(vec[1]), _format_float(vec[2])


def _format_float(value: float) -> str:
    return f"{value:.12g}"


def _csv_items(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [item for item in (part.strip() for part in text.split(",")) if item]


def _optional_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValidationError(f"布尔字段值无效: {value}")
