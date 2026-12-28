# -*- coding: utf-8 -*-
"""生成毕业设计论题（灶台离人干烧预警），按老师反馈改写选题依据与功能需求。"""
import re
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

TITLE = "基于YOLO的灶台离人干烧预警系统的设计与实现"

BASIS = (
    "厨房用火过程中，操作者常因接听电话、取放物品等原因临时离开灶台，"
    "锅内水分蒸干后极易引燃周边可燃物。现有的燃气报警与烟雾报警装置多在明火或浓烟产生之后动作，"
    "难以在起火之前完成干预。本项目采用计算机视觉方法识别火焰、锅具与人体位置，"
    "在火焰持续存在且操作者离开作业区域时分级预警并通知家庭成员，以降低厨房火灾的发生概率与损失。"
)

FEATURES = [
    ("用户管理", "系统区分普通用户与管理员，管理员可新增、修改与停用账号，用户可维护个人资料与登录口令。"),
    ("设备管理", "用户登记摄像头编号、安装位置与所属厨房，系统定时检测视频流连通状态，离线时在页面提示。"),
    ("火焰与锅具检测", "调用YOLO模型识别画面中的火焰、锅具与灶台区域，输出类别、位置与置信度，为后续判定提供依据。"),
    ("人体在位判定", "检测画面中的人体位置，判断其是否处于灶台作业区域之内，并记录离开作业区域的时刻。"),
    ("离人干烧判定", "当火焰持续存在且人体离开作业区域超过设定时长时，判定为离人干烧风险，并依持续时间划分风险等级。"),
    ("预警与通知", "按风险等级生成提示、警告与紧急三级预警，通过页面弹窗、声音提示与消息推送同时告知用户。"),
    ("家庭成员与通知对象管理", "维护家庭成员名单、联系方式与通知顺序，可按预警等级选择通知对象，避免漏报与重复打扰。"),
    ("预警统计", "按日、周、月统计预警次数、等级分布与处置结果，生成图表供用户查看厨房用火的安全状况。"),
    ("记录查询", "保存预警时间、现场截图与处置记录，支持按时间范围与风险等级检索，便于事后回看与责任追溯。"),
    ("阈值设置", "用户可调整离人判定时长、检测置信度与预警音量，以适应煲汤、炖煮等不同烹饪场景的需要。"),
]


def cjk(s):
    return len(re.findall(r"[\u4e00-\u9fff]", s))


def main():
    body = "".join("%d.%s。%s" % (i + 1, n, d) for i, (n, d) in enumerate(FEATURES))
    print("选题依据 总字符 %d / 汉字 %d" % (len(BASIS), cjk(BASIS)))
    print("功能需求 总字符 %d / 汉字 %d，条目 %d" % (len(body), cjk(body), len(FEATURES)))

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.space_before = Pt(0)
    st.paragraph_format.space_after = Pt(0)

    def para(text, bold=False, indent=True, size=12):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Pt(24) if indent else Pt(0)
        pf.line_spacing = 1.5
        r = p.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = "宋体"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        if bold:
            r.font.name = "黑体"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        return p

    para("题目：" + TITLE, bold=True, indent=False)
    para("选题依据：" + BASIS)
    para("功能需求：", bold=True, indent=False)
    for i, (name, desc) in enumerate(FEATURES):
        para("%d.%s。%s" % (i + 1, name, desc), indent=False)

    out = r"C:\Users\shiboyu\Desktop\毕设-灶台防干烧\02 论题\毕业设计论题_灶台离人干烧预警.docx"
    doc.save(out)
    print("saved", out)

    txt = "\n".join(["题目：" + TITLE, "选题依据：" + BASIS, "功能需求："] +
                    ["%d.%s。%s" % (i + 1, n, d) for i, (n, d) in enumerate(FEATURES)])
    with open(r"C:\Users\shiboyu\Desktop\毕设-灶台防干烧\02 论题\毕业设计论题_灶台离人干烧预警.txt", "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()