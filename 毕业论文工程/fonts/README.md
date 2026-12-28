# fonts/ 目录

本模板的字体与 Word 模板**完全相同**，不会自动换用其他字体（否则交出的 PDF 字体不合规而不自知）。

编译时先按字体名从系统加载；系统里没有时，从本目录按文件名加载；两处都找不到就**报错并告诉你缺哪个文件**。

| 用途 | 字体 | 文件名（Windows 字体目录 `C:\Windows\Fonts` 里） |
|---|---|---|
| 宋体（正文等） | SimSun | `simsun.ttc` |
| 黑体（标题等） | SimHei | `simhei.ttf` |
| 华文中宋（仅封面题目） | STZhongsong | `STZHONGS.TTF`（随 Microsoft Office 安装） |
| 西文与数字 | Times New Roman | `times.ttf` `timesbd.ttf` `timesi.ttf` `timesbi.ttf` |
| 代码 | Courier New | `cour.ttf` `courbd.ttf` `couri.ttf` `courbi.ttf` |

- **Windows 且装了 Office**：什么都不用做，系统里本来就有。
- **macOS / Linux / Overleaf**：把上表的文件从 Windows 复制到本目录。Overleaf 上就是在项目里建一个 `fonts` 文件夹，把文件上传进去。
- 数学字体（STIX Two Math）TeX Live 与 Overleaf 自带，不用准备。
- 文件名大小写按 Windows 原样；macOS 自带的 `Times New Roman.ttf`、`Courier New.ttf` 等名字也能识别。

**这些是微软的商业字体，请不要把字体文件提交到公开仓库或公开分享的 Overleaf 项目里。**
