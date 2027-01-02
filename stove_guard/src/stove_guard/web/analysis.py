"""Local image analysis and model selection."""
from __future__ import annotations

import base64
import binascii
import io
from urllib.parse import quote

from ..profiles import (
    FLAME, FUSIONS, FUSION_LABELS, FUSION_NAMES, IMAGE_BURNER, IMAGE_ORIENTED,
    IMAGE_OVERLAP, IMAGE_WARM, IMAGE_SECONDARY, IMAGE_TRIAL, POT, U2_RECOVER, installed_fusions,
)
from ..storage import StorageError
from . import html as H
from .pages import register_page
from .http import Request, Response
from .model_panel import resources
from .models_page import models_body


def register_analysis(router, site, render):
    def image_page(req: Request) -> Response:
        trial = ""
        choices = [("current", "当前监测配置")]
        hint = "切换后可用同一张图复测，不影响视频监测。"
        has_burner = (site.project_root / IMAGE_BURNER).is_file()
        has_overlap = (site.project_root / IMAGE_OVERLAP).is_file()
        if has_overlap:
            choices.append(("overlap", "P 组 · 定位优化复查"))
            hint = "火焰复查推理 4 次，阈值 0.30。仅影响本次图片。"
        if has_burner:
            choices.append(("burner", "K 组 · 多尺度复查"))
            hint = "火焰复查推理 4 次，阈值 0.30。仅影响本次图片。"
        if (site.project_root / FLAME[U2_RECOVER]).is_file():
            choices.append(("review", "E 组 · 多尺度复查"))
            hint = "多尺度复查对火焰推理 4 次，阈值 0.30，耗时更长。仅用于本次图片，不改变实时监测。"
            if (site.project_root / IMAGE_SECONDARY).is_file():
                choices.append(("joint", "E + I · 双模型复查"))
                hint = "火焰复查阈值为 0.30。多尺度推理 4 次，双模型推理 8 次，耗时更长。仅影响本次图片。"
                if (site.project_root / IMAGE_WARM).is_file():
                    choices.append(("triple", "E + I + J · 三模型复查"))
                if has_burner:
                    choices.append(("equal_k", "E + I + K · 等权三模型复查"))
                if (has_burner or has_overlap) and (site.project_root / IMAGE_ORIENTED).is_file():
                    if has_burner:
                        choices.append(("quad", "E + I + K + M · 等权四模型复查"))
                    hint = "每个模型推理 4 次，复查阈值为 0.30。四模型共推理 16 次，耗时较长，仅影响本次图片。"
                elif has_burner or (site.project_root / IMAGE_WARM).is_file():
                    hint = "火焰复查阈值为 0.30。单、双、三模型分别推理 4、8、12 次。三模型耗时最长，仅影响本次图片。"
        if (site.project_root / IMAGE_TRIAL).is_file():
            choices.append(("v11", "V11 · 图片实验"))
        available = installed_fusions(site.project_root)
        if available:
            choices[1:1] = [(k, FUSION_LABELS[k]) for k in available]
            active = site.service._detector_config({}, project_root=site.project_root).flame_profile
            if active:
                choices[0] = ("current", "当前监测配置 · " + FUSION_NAMES[active])
            hint = "四模型阈值 0.30，双模型 WBF 阈值约 0.4224。切换仅影响本次图片，不改变监测配置。"
        if len(choices) > 1:
            trial = H.field("本次火焰模型", "image_model", "current", kind="select", options=choices, hint=hint)
        body = f'''
<section class="hero"><div><h1>本地图片检测</h1><p class="muted">识别火焰、人体和锅具。图片仅在本机处理，无需启动摄像头。</p></div></section>
<form id="image-detection-form" class="image-workspace" action="/api/detect-image" method="post">
  <input type="hidden" name="csrf" value="{H.esc(req.csrf_token)}">
  <section class="card image-canvas">
    <div class="work-head"><h2>图片与检测框</h2>
      <div class="image-tools">
        <button type="button" id="image-compare" class="btn btn-small" hidden>查看原图</button>
        <button type="button" class="btn btn-small" data-enlarge="image-detection-preview" id="image-expand" hidden>放大查看</button>
      </div>
    </div>
    <div id="image-drop" class="image-detection-preview">
      <input id="detection-file" type="file" name="image" accept="image/jpeg,image/png,image/webp" required aria-describedby="image-file-help">
      <label for="detection-file" id="image-placeholder">
        <svg viewBox="0 0 64 56" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><rect x="5" y="7" width="47" height="42" rx="7"/><circle cx="19" cy="20" r="4"/><path d="m6 41 12-10 8 6 12-14 14 15"/><path d="M51 2v14m-7-7h14"/></svg>
        <strong>选择图片或拖到这里</strong><span>JPG、PNG、WebP · 最大 10 MB</span>
      </label>
      <img id="image-detection-preview" alt="所选图片预览" hidden>
    </div>
    <div class="work-head image-file-bar"><span id="image-filename" class="muted">尚未选择图片</span>
      <label class="btn btn-secondary" for="detection-file">选择图片</label>
    </div>
  </section>
  <section class="card image-inspector">
    <h2>检测设置</h2>
    {trial}
    <button type="submit" class="btn btn-primary">开始检测</button>
    <p id="image-detection-status" role="status" aria-live="polite">选图后点击开始检测，首次加载模型可能较慢。</p>
    <noscript><p>请启用浏览器 JavaScript 后再检测。</p></noscript>
    <h2>检测结果</h2>
    <div id="image-detection-results" aria-live="polite"><p class="muted">等待检测。这里将显示三类目标的检测状态、置信度和框坐标。</p></div>
  </section>
</form>
<p id="image-file-help" class="hint">最多 2000 万像素，长边超过 1600 像素会等比例缩小。按整张图片检测，不套用摄像头区域。图片默认不保存。</p>
<section class="card boundary-note"><h2>单张图片的能力边界</h2><p>图片检测展示当前可见目标及模型状态。单张图片无法判断人员离开时长、锅内液位或真实干烧，不触发离人计时、不写入预警记录，也不发送通知。</p><p>默认沿用系统当前的模型配置，实际加载的版本见检测结果。蓝色灶火仍有漏检，尚未通过实际厨房泛化验证。“模型已加载”仅表示后端可运行，“未检测到”不能解释为安全。自定义权重的验证状态需单独核对。</p></section>'''
        return render(req, "images", "本地图片检测", body)

    def detect_image(req: Request) -> Response:
        import warnings
        import cv2
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        raw = req.form.get("image_base64")
        if not isinstance(raw, str) or not raw:
            return Response.json({"error": "请选择图片后再检测"}, 400)
        if len(raw) > 14 * 1024 * 1024:
            return Response.json({"error": "图片不能超过 10 MB"}, 413)
        try:
            data = base64.b64decode(raw, validate=True)
            if len(data) > 10 * 1024 * 1024:
                return Response.json({"error": "图片不能超过 10 MB"}, 413)
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as image:
                    if image.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("仅支持 JPG、PNG 和 WebP 图片")
                    if image.width * image.height > 20_000_000:
                        raise ValueError("图片不能超过 2000 万像素")
                    original_size = list(image.size)
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((1600, 1600))
                    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except (ValueError, OSError, binascii.Error, UnidentifiedImageError, Image.DecompressionBombWarning, Image.DecompressionBombError):
            return Response.json({"error": "图片无效、格式不支持或尺寸过大，请重新选择 JPG、PNG 或 WebP"}, 400)
        try:
            choice = req.param("image_model", default="current")
            modes = {"current": {}, "v11": {"trial": True}, "review": {"review": True},
                     "joint": {"joint": True}, "triple": {"triple": True},
                     "burner": {"burner": True}, "equal_k": {"equal_k": True},
                     "quad": {"quad": True}, "overlap": {"overlap": True}, "quad_p": {"quad_p": True},
                     "em_tta": {"em_tta": True}}
            if choice not in modes:
                return Response.json({"error": "图片模型选项无效"}, 400)
            result = site.service.detect_image(frame, **modes[choice])
        except RuntimeError as exc:
            return Response.json({"error": str(exc)}, 409)
        except Exception:
            return Response.json({"error": "模型检测失败，请检查本地模型配置后重试"}, 503)
        jpeg = result.pop("jpeg")
        result["image"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        result["original_size"] = original_size
        return Response.json(result)


    def select_models(req: Request) -> Response:
        try:
            changes = {}
            for key, catalog in (("weights_path", FLAME), ("cookware_weights_path", POT)):
                choice = req.param(key)
                if choice == "keep":
                    continue
                if choice == "auto":
                    changes[key] = ""
                elif key == "weights_path" and choice in FUSIONS:
                    if choice not in installed_fusions(site.project_root):
                        raise ValueError("所选融合方案的权重文件不完整")
                    changes[key] = "@" + choice
                elif choice in catalog and (site.project_root / catalog[choice]).is_file():
                    changes[key] = catalog[choice]
                else:
                    raise ValueError("所选权重不可用")
            zoom = req.param("stove_zoom", default="keep")
            if zoom != "keep":
                if zoom not in {"on", "off"}:
                    raise ValueError("灶台局部复查模式无效")
                changes["stove_zoom"] = zoom == "on"
            lighting = req.param("lighting", default="keep")
            if lighting != "keep":
                if lighting not in {"auto", "off"}:
                    raise ValueError("低照度模式无效")
                changes["low_light"] = lighting == "auto"
            confidence = req.param("confidence")
            if confidence != "keep":
                if confidence not in {"0.35", "0.50"}:
                    raise ValueError("阈值无效")
                changes["cookware_confidence"] = float(confidence)
            if changes:
                site.service.select_models(changes)
        except (ValueError, StorageError) as exc:
            return Response.redirect("/models?err=" + quote(str(exc)))
        return Response.redirect("/models?flash=" + quote("检测配置已保存"))

    def models_page(req: Request) -> Response:
        return render(req, "models", "模型与数据", models_body(req, site, site.project_root))

    register_page(router, "images", image_page)
    router.add("POST", "/api/detect-image", detect_image)
    register_page(router, "models", models_page)
    router.add("POST", "/models/select", select_models, admin=True)
    router.add("GET", "/api/resources", lambda req: Response.json(resources()))
