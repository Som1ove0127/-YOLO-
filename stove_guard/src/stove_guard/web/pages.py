"""One definition for each primary page, its access level and navigation."""
from dataclasses import dataclass

from .http import Handler, Router


@dataclass(frozen=True)
class Page:
    path: str
    label: str
    management: bool = False
    admin: bool = False


PAGES = {
    "overview": Page("/", "监控总览"),
    "monitor": Page("/monitor", "监测开关"),
    "images": Page("/images", "图片检测"),
    "defense": Page("/defense", "视频分析"),
    "simulation": Page("/simulation", "三维仿真"),
    "events": Page("/events", "预警记录"),
    "stats": Page("/stats", "统计分析"),
    "cameras": Page("/cameras", "设备管理", management=True, admin=True),
    "settings": Page("/settings", "阈值与通知", management=True, admin=True),
    "models": Page("/models", "模型与数据", management=True),
    "users": Page("/users", "用户管理", management=True, admin=True),
    "help": Page("/help", "使用说明", management=True),
}
PAGE_KEYS = {page.path: key for key, page in PAGES.items()}


def register_page(router: Router, key: str, handler: Handler) -> None:
    page = PAGES[key]
    router.add("GET", page.path, handler, admin=page.admin)
