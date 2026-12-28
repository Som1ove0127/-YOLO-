%% =====================================================================
%%  htuthesis.cls —— 河南师范大学本科毕业论文（设计）LaTeX 模板
%%
%%  依据：学院 2026 年 10 月修改的两份 Word 模板（《本科毕业论文格式》《网络工程本科毕业论文格式》）。
%%  所有位置、行距、间距都是从这两份模板导出的 PDF 上逐项量出来的（见 开发说明.md 第十节）。
%%  取值规则：以 PDF 的实际排版为准；学院没有出现过的内容（公式、代码、算法等）才由本模板自定。
%%  注释里的“规格书 x.x”是早期（修订版 v3）的章节号，只作线索，与学院 Word 模板不一致时以学院模板为准。
%%  引擎：XeLaTeX（TeX Live 2023 及以上 / Overleaf）
%%
%%  使用者（学生）不需要读这个文件：只需填写 main.tex 中的 \htusetup、
%%  写正文即可，参见 README.md。
%%
%%  维护者：学院改动格式要求时，只改下面“参数区”。
%% =====================================================================
\NeedsTeXFormat{LaTeX2e}[2022/06/01]
\ProvidesClass{htuthesis}[2026/12/24 v1.6.1 Henan Normal University undergraduate thesis]

\RequirePackage{iftex}
\ifXeTeX\else
  \ClassError{htuthesis}{本模板必须使用 XeLaTeX 编译}%
    {请把编译器改为 XeLaTeX（Overleaf：菜单 -> Compiler -> XeLaTeX；本地：latexmk 会自动选择）。}
  \expandafter\@@end
\fi

%% =====================================================================
%%  一、参数区（规格书第 17 节）。所有长度一律用 bp（1bp = 1/72 英寸 = Word 的 1 磅）
%% =====================================================================

%% ---- 页边距（学院 Word 的页面设置）-------------------------------------
%% 摘要至致谢：上下 2.54cm（72bp），左右 3.17cm（89.85bp）；每行 34 字，每页 29 行
\newcommand*\htuP@paperwidth{210mm}
\newcommand*\htuP@paperheight{297mm}
\newcommand*\htuP@margintop{72bp}
\newcommand*\htuP@marginside{89.85bp}
%% 封面、声明页：上下 2cm，左 2.5cm，右 1.5cm
\newcommand*\htuP@covermargintop{56.7bp}
\newcommand*\htuP@covermarginleft{70.9bp}
\newcommand*\htuP@covermarginright{42.55bp}

%% ---- 行距（实测）--------------------------------------------------------
%% 宋体、黑体单倍行高 = 1.297 × 字号，1.5 倍再乘 1.5：小四 23.35bp、小三 29.18bp；五号单倍 13.62bp。
%% 行内位置：文字基线在行顶下方 1 个字号处，1.5 倍多出来的空白全部在文字下方。
%% 英文摘要整行都是 Times New Roman 时，1.5 倍行距为 20.7bp。
\newcommand*\htuP@bodyskip{23.35}      % 正文：小四 1.5 倍
\newcommand*\htuP@chapskip{29.18}      % 章标题等：小三 1.5 倍
\newcommand*\htuP@tableskip{13.62}     % 题注、表格、参考文献：五号单倍
\newcommand*\htuP@enskip{20.7}         % 英文摘要正文
\newcommand*\htuP@entitleskip{25.8}    % 英文题目折行时的行距。学院批注写“单倍行距”，但两份模板实际排成 1.5 倍；
                                       % 若学院要求严格单倍，改为 17.25
\newcommand*\htuP@glyphdesc{141}       % 字身下沿占字号的千分比

%% ---- 垂直位置（距页面顶边的基线，实测） ---------------------------------
\newcommand*\htuP@topskip{12bp}        % 每页首行正文 84.0bp
\newcommand*\htuP@headheight{12bp}
\newcommand*\htuP@headsep{20.4bp}      % 页眉文字 51.6bp
\newcommand*\htuP@footskip{20.3bp}     % 页码 790.2bp
\newcommand*\htuP@chapdrop{26}         % 章标题、参考文献、致谢前空一行：基线 113.0bp
\newcommand*\htuP@tableafter{20.75bp}  % 表格底线之后空一行（底线到下一行正文基线 33.5bp）

%% ---- 页眉 ---------------------------------------------------------------
\newcommand*\htuP@headrulewidth{0.72bp}
\newcommand*\htuP@headrulegap{3.6bp}   % 页眉基线到横线上沿

%% ---- 封面（距页面顶边的基线位置，实测） ----------------------------------
\newcommand*\htuP@covertitle{235.1bp}  % 论文题目首行；折行行距 31.2bp
\newcommand*\htuP@coverinfo{389.7bp}   % 信息栏第一行；行距 31.2bp
\newcommand*\htuP@coverdate{670.9bp}   % 日期

%% ---- 华文中宋“加粗”（规格书 5：Word 为软件模拟粗体，以样张校准） ---------
\newcommand*\htuP@fakebold{2.5}

%% ---- 三线表（规格书 8） -------------------------------------------------
\newcommand*\htuP@heavyrule{1.5bp}
\newcommand*\htuP@lightrule{0.75bp}
%% 表格默认宽度：full = 与版心等宽（学校 Word 模板的三张示例表宽为版心的 100%、100%、96%）；
%% auto = 按内容；也可以写 0～1 的小数（占版心的比例）或长度。单张表用 \begin{htutable}[width=…] 覆盖。
\newcommand*\htuP@tablewidth{full}

%% ---- 代码清单（规格书 9.2） ---------------------------------------------
\newcommand*\htuP@coderule{0.5bp}
\newcommand*\htuP@codesep{4bp}

%% ---- 数学字体（规格书 5：学院未规定，用 STIX Two Math） -------------------
\newcommand*\htu@mathfontname{STIX Two Math}

%% =====================================================================
%%  二、字号 / 行距（固定值，单位 bp）
%% =====================================================================
\newcommand*\htuS@xiaoer{\fontsize{18bp}{24.9bp}\selectfont}     % 小二（目录标题）
\newcommand*\htuS@sanhao{\fontsize{16bp}{31.2bp}\selectfont}     % 三号（声明页标题、封面日期）
\newcommand*\htuS@xiaosan{\fontsize{15bp}{\htuP@chapskip bp}\selectfont}      % 小三 1.5 倍
\newcommand*\htuS@xiaosanen{\fontsize{15bp}{\htuP@entitleskip bp}\selectfont} % 英文题目
\newcommand*\htuS@sihao{\fontsize{14bp}{31.2bp}\selectfont}      % 四号（封面校名框、原创性声明）
\newcommand*\htuS@sihaofixed{\fontsize{14bp}{30bp}\selectfont}   % 四号，固定值 30 磅（授权说明）
\newcommand*\htuS@xiaosi{\fontsize{12bp}{\htuP@bodyskip bp}\selectfont}   % 小四 1.5 倍（正文）
\newcommand*\htuS@wuhao{\fontsize{10.5bp}{\htuP@tableskip bp}\selectfont} % 五号单倍
\newcommand*\htuS@algo{\fontsize{10.5bp}{16bp}\selectfont}       % 算法：学院未规定，沿用 16bp（行内常有下标）
\newcommand*\htuS@xiaowu{\fontsize{9bp}{11.7bp}\selectfont}      % 小五单倍

%% =====================================================================
%%  三、文档类选项：type=thesis | design
%% =====================================================================
\RequirePackage{kvoptions}
\SetupKeyvalOptions{family=htu,prefix=htu@opt@}
\DeclareStringOption[thesis]{type}
\DeclareDefaultOption{%
  \ClassError{htuthesis}{未知的文档类选项 `\CurrentOption'}%
    {htuthesis 只有一个选项：type=thesis（毕业论文，默认）或 type=design（毕业设计）。}}
\ProcessKeyvalOptions*
\def\htu@typename{}
\def\htu@tmp@a{thesis}\ifx\htu@opt@type\htu@tmp@a \def\htu@typename{本科毕业论文}\fi
\def\htu@tmp@a{design}\ifx\htu@opt@type\htu@tmp@a \def\htu@typename{本科毕业设计}\fi
\ifx\htu@typename\@empty
  \ClassError{htuthesis}{type 的取值只能是 thesis 或 design，而不是 `\htu@opt@type'}{}
\fi

\LoadClass[a4paper,oneside,openany]{book}

%% =====================================================================
%%  四、宏包与字体（规格书第 5 节）
%%  先按字体名从系统加载；系统没有时，从 fonts/ 目录按文件名加载；
%%  两处都找不到时报错并写明缺哪个文件。不静默换用其他字体。
%% =====================================================================
\RequirePackage{etoolbox}
\RequirePackage{fontspec}

\newif\ifhtu@found
\def\htu@missing{}
\newcommand\htu@addmissing[2]{%
  \g@addto@macro\htu@missing{\MessageBreak * #1 ：#2}}

% 单个字体：\htu@findsingle{标记}{系统字体名}{候选文件名(含扩展名,逗号分隔)}{缺失时的提示}
\newcommand\htu@findsingle[4]{%
  \htu@foundfalse
  \IfFontExistsTF{#2}{%
    \expandafter\gdef\csname htu@#1@name\endcsname{#2}%
    \expandafter\gdef\csname htu@#1@opts\endcsname{}%
    \htu@foundtrue}{}%
  \ifhtu@found\else
    \@for\htu@cand:=#3\do{%
      \ifhtu@found\else
        \IfFileExists{./fonts/\htu@cand}{%
          \filename@parse{\htu@cand}%
          \expandafter\xdef\csname htu@#1@name\endcsname{\filename@base}%
          \expandafter\xdef\csname htu@#1@opts\endcsname{Path=./fonts/,Extension=.\filename@ext}%
          \htu@foundtrue}{}%
      \fi}%
  \fi
  \ifhtu@found\else\htu@addmissing{#2}{#4}\fi}

% 带粗斜体的字体族：\htu@findfamily{标记}{系统字体名}{扩展名:正体:粗体:斜体:粗斜体, ...}{缺失提示}
\def\htu@tryset#1:#2:#3:#4:#5\@nil{%
  \IfFileExists{./fonts/#2.#1}{\IfFileExists{./fonts/#3.#1}{%
  \IfFileExists{./fonts/#4.#1}{\IfFileExists{./fonts/#5.#1}{%
    \expandafter\xdef\csname htu@\htu@curtag @name\endcsname{#2}%
    \expandafter\xdef\csname htu@\htu@curtag @opts\endcsname{%
      Path=./fonts/,Extension=.#1,UprightFont=#2,BoldFont=#3,ItalicFont=#4,BoldItalicFont=#5}%
    \htu@foundtrue}{}}{}}{}}{}}
\newcommand\htu@findfamily[4]{%
  \htu@foundfalse
  \def\htu@curtag{#1}%
  \IfFontExistsTF{#2}{%
    \expandafter\gdef\csname htu@#1@name\endcsname{#2}%
    \expandafter\gdef\csname htu@#1@opts\endcsname{}%
    \htu@foundtrue}{}%
  \ifhtu@found\else
    \@for\htu@set:=#3\do{%
      \ifhtu@found\else\expandafter\htu@tryset\htu@set\@nil\fi}%
  \fi
  \ifhtu@found\else\htu@addmissing{#2}{#4}\fi}

\htu@findsingle{song}{SimSun}{simsun.ttc,SimSun.ttc,SIMSUN.TTC,simsun.ttf,SimSun.ttf}%
  {宋体。请把 Windows 字体目录（C:\string\Windows\string\Fonts）里的 simsun.ttc 复制到 fonts/ 目录}
\htu@findsingle{hei}{SimHei}{simhei.ttf,SimHei.ttf,SIMHEI.TTF}%
  {黑体。请复制 simhei.ttf 到 fonts/ 目录}
\htu@findsingle{zhs}{STZhongsong}{STZHONGS.TTF,stzhongs.ttf,STZhongsong.ttf,STZHONGS.ttf}%
  {华文中宋（随 Microsoft Office 安装）。请复制 STZHONGS.TTF 到 fonts/ 目录}
\htu@findfamily{tnr}{Times New Roman}%
  {ttf:times:timesbd:timesi:timesbi,%
   ttf:TIMES:TIMESBD:TIMESI:TIMESBI,%
   ttf:Times New Roman:Times New Roman Bold:Times New Roman Italic:Times New Roman Bold Italic}%
  {Times New Roman。请复制 times.ttf、timesbd.ttf、timesi.ttf、timesbi.ttf 到 fonts/ 目录}
\htu@findfamily{cour}{Courier New}%
  {ttf:cour:courbd:couri:courbi,%
   ttf:COUR:COURBD:COURI:COURBI,%
   ttf:Courier New:Courier New Bold:Courier New Italic:Courier New Bold Italic}%
  {Courier New。请复制 cour.ttf、courbd.ttf、couri.ttf、courbi.ttf 到 fonts/ 目录}

% 数学字体：先按名称查找，再按文件名在 TeX Live 中查找（Linux/macOS 的 TeX Live 字体通常没注册到系统字体库，
% 按名称找不到），最后找 fonts/STIXTwoMath-Regular.otf
\htu@foundfalse
\IfFontExistsTF{\htu@mathfontname}{\def\htu@math@name{\htu@mathfontname}\def\htu@math@opts{}\htu@foundtrue}{}
\ifhtu@found\else
  \IfFontExistsTF{STIXTwoMath-Regular.otf}{\def\htu@math@name{STIXTwoMath-Regular.otf}\def\htu@math@opts{}\htu@foundtrue}{}
\fi
\ifhtu@found\else
  \IfFileExists{./fonts/STIXTwoMath-Regular.otf}{%
    \def\htu@math@name{STIXTwoMath-Regular}\def\htu@math@opts{Path=./fonts/,Extension=.otf}%
    \htu@foundtrue}{}
\fi
\ifhtu@found\else
  \htu@addmissing{\htu@mathfontname}{数学字体。TeX Live 与 Overleaf 自带（stix2-otf 包）；若缺失请安装，或放 STIXTwoMath-Regular.otf 到 fonts/ 目录}
\fi

\ifx\htu@missing\@empty\else
  \ClassError{htuthesis}{缺少模板要求的字体：\htu@missing}%
    {本模板不会自动换用其他字体（否则交出的 PDF 字体不合规而不自知）。把上面列出的字体文件放进 fonts/ 目录后重新编译，详见 README.md“字体”一节。}
  \expandafter\@@end
\fi

\newcommand\htu@fontcmd[3]{%
  \edef\htu@tmp{\noexpand#1{#2}\ifx\relax#3\relax\else[#3]\fi}\htu@tmp}

%% 西文：Times New Roman（正文、无衬线都用它；规格书 5：“全文西文与数字”）；代码：Courier New
\htu@fontcmd\setmainfont{\htu@tnr@name}{\htu@tnr@opts}
\htu@fontcmd\setsansfont{\htu@tnr@name}{\htu@tnr@opts}
\htu@fontcmd\setmonofont{\htu@cour@name}{\htu@cour@opts}

%% 中文：ctex（XeLaTeX 下由它加载 xeCJK）。scheme=plain：只提供中文支持，不改章节标题格式和名称；
%% fontset=none：不自动选字体，下面按规格书第 5 节自己指定。
\RequirePackage[scheme=plain,fontset=none]{ctex}
\htu@fontcmd\setCJKmainfont{\htu@song@name}{\htu@song@opts}
\htu@fontcmd\setCJKsansfont{\htu@hei@name}{\htu@hei@opts}
\htu@fontcmd\setCJKmonofont{\htu@song@name}{\htu@song@opts}      % 代码中的中文注释用宋体
\edef\htu@tmp{\noexpand\setCJKfamilyfont{htusong}{\htu@song@name}\ifx\htu@song@opts\@empty\else[\htu@song@opts]\fi}\htu@tmp
\edef\htu@tmp{\noexpand\setCJKfamilyfont{htuhei}{\htu@hei@name}\ifx\htu@hei@opts\@empty\else[\htu@hei@opts]\fi}\htu@tmp
% 华文中宋只有常规字重；Word 的“加粗”是软件模拟，这里只对它开启 xeCJK 的 AutoFakeBold
\edef\htu@tmp{\noexpand\setCJKfamilyfont{htuzhs}{\htu@zhs@name}[\htu@zhs@opts\ifx\htu@zhs@opts\@empty\else,\fi AutoFakeBold=\htuP@fakebold]}\htu@tmp

\newcommand*\htu@song{\CJKfamily{htusong}}   % 宋体
\newcommand*\htu@hei{\CJKfamily{htuhei}}     % 黑体
\newcommand*\htu@zhs{\CJKfamily{htuzhs}}     % 华文中宋（仅封面题目）
% 圈码脚注用：直接选宋体，不依赖 xeCJK 对 ①② 的字符类别
\edef\htu@tmp{\noexpand\newfontfamily\noexpand\htu@songface{\htu@song@name}\ifx\htu@song@opts\@empty\else[\htu@song@opts]\fi}\htu@tmp
\xeCJKsetup{}
% 标题里字与字之间的空：半角空格 = 0.5em。写进目录和书签时不展开
\DeclareRobustCommand\htu@hs{\hskip.5em\relax}

%% =====================================================================
%%  五、版心、行距、页面样式
%% =====================================================================
\RequirePackage[paperwidth=\htuP@paperwidth,paperheight=\htuP@paperheight,
  top=\htuP@margintop,bottom=\htuP@margintop,left=\htuP@marginside,right=\htuP@marginside,
  headheight=\htuP@headheight,headsep=\htuP@headsep,footskip=\htuP@footskip]{geometry}

\renewcommand\normalsize{%
  \@setfontsize\normalsize{12bp}{\htuP@bodyskip bp}%
  \abovedisplayskip 3bp\relax \abovedisplayshortskip 3bp\relax
  \belowdisplayskip 3bp\relax \belowdisplayshortskip 3bp\relax}
\renewcommand\small{\@setfontsize\small{10.5bp}{\htuP@tableskip bp}%
  \abovedisplayskip 3bp\relax \belowdisplayskip 3bp\relax
  \abovedisplayshortskip 3bp\relax \belowdisplayshortskip 3bp\relax}
\renewcommand\footnotesize{\@setfontsize\footnotesize{9bp}{11.7bp}%
  \abovedisplayskip 3bp\relax \belowdisplayskip 3bp\relax
  \abovedisplayshortskip 3bp\relax \belowdisplayshortskip 3bp\relax}
\renewcommand\large{\@setfontsize\large{14bp}{27.2bp}}
\renewcommand\Large{\@setfontsize\Large{15bp}{\htuP@chapskip bp}}

\setlength\parskip{0bp}
% 首行缩进 2 字符 = 2 × 12bp = 24bp。不能写在 \normalsize 里：kernel 的 \caption 会调用 \normalsize，
% 那样会让题注行也带上缩进。
\setlength\parindent{24bp}
\setlength\topskip{\htuP@topskip}
\setlength\lineskip{0bp}\setlength\normallineskip{0bp}
\setlength\lineskiplimit{0bp}
\raggedbottom
% 孤行控制：Word 默认开启
\widowpenalty=10000 \clubpenalty=10000
\emergencystretch=2em                          % 英文长词行不再溢出版心
\setcounter{secnumdepth}{2}
\setcounter{tocdepth}{1}                      % 目录两级：章、节

% Word 行盒撑杆：行距 L(bp)，字号 S(bp)。基线 = 行顶 + S，其余空白在基线下方
\newcommand\htu@strut[2]{%
  \vrule\@height#2bp\@depth\dimexpr#1bp-#2bp\relax\@width\z@}
% 算法行用：L 与字号之差主要放在文字上方，基线离行底 0.291S（框内上下留白更匀称）
\newcommand\htu@bstrut[2]{%
  \vrule\@height\dimexpr#1bp-#2bp*291/1000\relax\@depth\dimexpr#2bp*291/1000\relax\@width\z@}
% 居中版撑杆：行盒总高仍为 L，字身框（字号 S）在行盒内上下居中。用于表格行这类“上下都有线”的行。
% L=13.62、S=10.5 时：高 10.58bp、深 3.04bp，拉丁字母的下伸部分（约 2.3bp）装得下。
\newcommand\htu@cstrut[2]{%
  \vrule\@height\dimexpr#1bp/2+#2bp/2-#2bp*\htuP@glyphdesc/1000\relax
        \@depth\dimexpr#1bp/2-#2bp/2+#2bp*\htuP@glyphdesc/1000\relax \@width\z@}
% 模拟 Word 的“段前间距”：前一段结束后插入固定垂直空白（其后若接带撑杆的行盒，位置精确）
\newcommand\htu@vgap[1]{\par\nointerlineskip\vskip#1\relax}
% 同上，但从上一行正文的基线量起（不受该行有无下伸字符影响）：基线到下一元素顶边恰为 #1
\newcommand\htu@vgapfrombase[1]{\par
  \ifdim\prevdepth>-\@m\p@ \@tempdima\dimexpr#1-\prevdepth\relax \else \@tempdima\dimexpr#1\relax \fi
  \nointerlineskip\vskip\@tempdima}
% 模拟 Word 的“段后间距”：元素之后空白 #1，再接正文；下一行正文的基线 = 空白末端 + 12bp（一个字号）
\newcommand\htu@bodydepth{\dimexpr\htuP@bodyskip bp-12bp\relax}
\newcommand\htu@aftergap[1]{\par\vskip#1\relax\prevdepth\htu@bodydepth}

%% ---- 页面样式（不用 fancyhdr：位置按 Word 精确控制） -------------------
\def\htu@headertext{河南师范大学\htu@typename}
\newcommand\htu@headbox{%
  \vtop{%
    \setbox\z@\hbox to\textwidth{\hss\normalfont\htuS@xiaowu\htu@song\htu@headertext\hss}%
    \dp\z@\z@ \box\z@
    \kern\htuP@headrulegap
    \hrule\@height\htuP@headrulewidth\@width\textwidth}}
\newcommand\htu@footbox{\hb@xt@\textwidth{\hss\normalfont\htuS@xiaowu\thepage\hss}}

\def\ps@htuempty{\let\@mkboth\@gobbletwo
  \def\@oddhead{}\def\@oddfoot{}\let\@evenhead\@oddhead\let\@evenfoot\@oddfoot}
\def\ps@htufront{\let\@mkboth\@gobbletwo           % 中英文摘要：页眉与正文相同；大写罗马页码
  \def\@oddhead{\htu@headbox}\def\@oddfoot{\htu@footbox}\let\@evenhead\@oddhead\let\@evenfoot\@oddfoot}
\def\ps@htutoc{\let\@mkboth\@gobbletwo             % 目录：页眉与正文相同，不显示页码
  \def\@oddhead{\htu@headbox}\def\@oddfoot{}\let\@evenhead\@oddhead\let\@evenfoot\@oddfoot}
\def\ps@htumain{\let\@mkboth\@gobbletwo            % 主体与后置部分：页眉 + 阿拉伯页码
  \def\@oddhead{\htu@headbox}\def\@oddfoot{\htu@footbox}\let\@evenhead\@oddhead\let\@evenfoot\@oddfoot}
\let\ps@plain\ps@htumain                           % 章首页同样有页眉（不让 plain 去掉页眉）
\let\ps@headings\ps@htumain
\let\ps@myheadings\ps@htumain
\pagestyle{htuempty}

\renewcommand\frontmatter{\clearpage\@mainmatterfalse\pagenumbering{Roman}\pagestyle{htufront}}
\renewcommand\mainmatter{\clearpage\@mainmattertrue\pagenumbering{arabic}\pagestyle{htumain}}
\let\backmatter\relax
%% =====================================================================
%%  六、章节标题（规格书 6.3）
%% =====================================================================
%% 章：黑体小三 1.5 倍行距，顶格左对齐，另起一页，标题前空一行（基线距页面顶 113.0bp）；
%% 编号为 Times New Roman，编号与标题之间空 1em；进目录。
%% 标题里写的全角空格（“绪　论”）按学院模板缩成半角空格的宽度。
\ExplSyntaxOn
\cs_new_protected:Npn \htu@halfspaces #1#2
  { \tl_set:Nn #1 { #2 } \tl_replace_all:Nnn #1 { 　 } { \htu@hs } }
\ExplSyntaxOff
\renewcommand\chapter{\clearpage\global\@topnum\z@\@afterindenttrue\secdef\htu@chap@num\htu@chap@star}
\def\htu@chap@num[#1]#2{%
  \refstepcounter{chapter}%
  \htu@halfspaces\htu@chaptoc{#1}\htu@halfspaces\htu@chaptitle{#2}%
  \addcontentsline{toc}{chapter}{\protect\numberline{\thechapter}\unexpanded\expandafter{\htu@chaptoc}}%
  \htu@chaphead{\thechapter\hskip1em\relax\htu@chaptitle}}
\def\htu@chap@star#1{\phantomsection\htu@halfspaces\htu@chaptitle{#1}\htu@chaphead{\htu@chaptitle}}
\newcommand\htu@chaphead[1]{%
  \begingroup
    \parindent\z@ \raggedright \normalfont\htuS@xiaosan\htu@hei
    \leavevmode\vrule\@height\dimexpr\htuP@chapdrop bp+15bp\relax\@depth\z@\@width\z@
    #1\htu@strut{\htuP@chapskip}{15}\par\nobreak
  \endgroup
  \prevdepth\htu@bodydepth
  \@afterheading}

% 节：黑体小四，顶格；条：宋体小四，顶格；都是 1.5 倍行距。段前段后 0；编号后一个空格。
% 注意：\@startsection 的“后间距”必须为正值，否则会变成行内标题；这里用 1sp（≈0.00002pt，可忽略）。
\renewcommand\section{\@startsection{section}{1}{\z@}{0bp}{1sp}%
  {\normalfont\htuS@xiaosi\htu@hei\raggedright}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{0bp}{1sp}%
  {\normalfont\htuS@xiaosi\htu@song\raggedright}}
% 编号后的空：节 1em，条 0.5em
\def\htu@numsep@section{1em}\def\htu@numsep@subsection{.5em}\def\htu@numsep@subsubsection{.5em}
\def\@seccntformat#1{\csname the#1\endcsname\hskip\csname htu@numsep@#1\endcsname\relax}
\def\@hangfrom#1{\noindent #1}                     % 折行回到左边界，不悬挂
% 规格书只有三级标题；四级及以下给出警告，并按三级样式不编号处理
\renewcommand\subsubsection{\ClassWarning{htuthesis}{规范只有三级标题（章、节、条），\string\subsubsection\space 不在规范内}%
  \@startsection{subsubsection}{3}{\z@}{0bp}{1sp}{\normalfont\htuS@xiaosi\htu@song\raggedright}}
\renewcommand\paragraph{\ClassWarning{htuthesis}{规范只有三级标题，\string\paragraph\space 不在规范内}%
  \@startsection{paragraph}{4}{\z@}{0bp}{1sp}{\normalfont\htuS@xiaosi\htu@song\raggedright}}
\renewcommand\subparagraph{\ClassWarning{htuthesis}{规范只有三级标题，\string\subparagraph\space 不在规范内}%
  \@startsection{subparagraph}{5}{\z@}{0bp}{1sp}{\normalfont\htuS@xiaosi\htu@song\raggedright}}

% 居中的页首标题行：#1 字体与字号  #2 行距  #3 字号  #4 段前(bp数值)  #5 内容  #6 段后(长度)
\newcommand\htu@centerhead[6]{%
  \par\nointerlineskip\begingroup
    \parindent\z@ \centering \normalfont #1\relax
    \leavevmode\vrule\@height\dimexpr#4bp+#3bp\relax\@depth\z@\@width\z@
    #5\htu@strut{#2}{#3}\par\nobreak
  \endgroup
  \vskip#6\relax\prevdepth\htu@bodydepth}

% 后置部分标题（参考文献、致谢、附录）：黑体小三 1.5 倍行距，居中，另起一页，无编号，进目录
\newcommand\htu@backtitle[1]{%
  \clearpage\phantomsection
  \addcontentsline{toc}{chapter}{#1}%
  \htu@centerhead{\htuS@xiaosan\htu@hei}{\htuP@chapskip}{15}{\htuP@chapdrop}{#1}{0bp}%
  \@afterindenttrue\@afterheading}

%% =====================================================================
%%  七、目录（规格书 12.3）：两级；页码右对齐于版心右边界，点状引导线
%% =====================================================================
\renewcommand\@pnumwidth{1.55em}
\renewcommand\@tocrmarg{2.55em}
\newcommand\htu@numberline[1]{#1\hskip1em\relax}   % 编号后空 1em
\newcommand\htu@tocline[4]{%
  \begingroup
    #1\relax\parindent\z@ \leftskip#2\relax \rightskip\@tocrmarg \parfillskip-\@tocrmarg
    \interlinepenalty\@M \leavevmode
    \let\numberline\htu@numberline
    #3\nobreak
    \leaders\hbox to4bp{\hss\raise3.8bp\hbox{\normalfont.}\hss}\hfill\nobreak   % 点距 4bp、点心在基线上 4.4bp，同学院模板的“……”；各级粗细一致
    \hbox{#4}\par
  \endgroup}
\renewcommand*\l@chapter[2]{\htu@tocline{\normalfont\htuS@xiaosi\htu@hei}{0bp}{#1}{#2}}
\renewcommand*\l@section[2]{\htu@tocline{\normalfont\htuS@xiaosi\htu@song}{18bp}{#1}{#2}}
\renewcommand\tableofcontents{%
  \clearpage\pagestyle{htutoc}\phantomsection
  \htu@centerhead{\htuS@xiaoer\htu@hei}{24.9}{18}{35.5}{目\htu@hs 录}{12.2bp}%   基线 125.5bp，到第一条 31.1bp
  \@starttoc{toc}\clearpage\pagestyle{htufront}}

%% =====================================================================
%%  八、论文信息接口 \htusetup（规格书 1.3：信息只填一次，标签和分隔符由模板生成）
%% =====================================================================
\newcommand*\htu@title{XXXXXXXX系统的设计与实现}
\newcommand*\htu@title@en{Design and Implementation of XXXXXXXX System}
\newcommand*\htu@studentid{XXXXXXXX}
\newcommand*\htu@school{软件学院}
\newcommand*\htu@major{XXXX}
\newcommand*\htu@grade{XXXX级XXXXX}
\newcommand*\htu@author{XXX}
\newcommand*\htu@supervisor{XXX}
\newcommand*\htu@date{XXXX年XX月}
\newcommand*\htu@kw@cn{关键词1；关键词2；关键词3}
\newcommand*\htu@kw@en{keyword 1；keyword 2；keyword 3}

\ExplSyntaxOn
\cs_new_protected:Npn \htu@normalize@kw #1
  {
    \tl_set:Nn \l_tmpa_tl { #1 }
    \tl_replace_all:Nnn \l_tmpa_tl { ， } { , }
    \tl_replace_all:Nnn \l_tmpa_tl { ； } { , }
    \tl_replace_all:Nnn \l_tmpa_tl { ; } { , }
    \tl_replace_all:Nnn \l_tmpa_tl { 、 } { , }
    \clist_set:NV \l_tmpa_clist \l_tmpa_tl
  }
\cs_new_protected:Npn \htu@setkeywords@cn #1
  {
    \htu@normalize@kw { #1 }
    % 关键词之间用全角分号“；”，最后一个后面不加标点
    \tl_gset:Nx \htu@kw@cn { \clist_use:Nn \l_tmpa_clist { ； } }
  }
\cs_new_protected:Npn \htu@setkeywords@en #1
  {
    \htu@normalize@kw { #1 }
    % Keywords 之间用全角分号（学院两份 Word 模板的英文关键词都是这样写的）
    \tl_gset:Nx \htu@kw@en { \clist_use:Nn \l_tmpa_clist { ； } }
  }
\keys_define:nn { htuthesis/setup }
  {
    title       .code:n = { \gdef\htu@title{#1} } ,
    title-en    .code:n = { \gdef\htu@title@en{#1} } ,
    student-id  .code:n = { \gdef\htu@studentid{#1} } ,
    school      .code:n = { \gdef\htu@school{#1} } ,
    major       .code:n = { \gdef\htu@major{#1} } ,
    grade       .code:n = { \gdef\htu@grade{#1} } ,
    author      .code:n = { \gdef\htu@author{#1} } ,
    supervisor  .code:n = { \gdef\htu@supervisor{#1} } ,
    date        .code:n = { \gdef\htu@date{#1} } ,
    keywords    .code:n = { \htu@setkeywords@cn{#1} } ,
    keywords-en .code:n = { \htu@setkeywords@en{#1} } ,
    table-width .code:n = { \def\htuP@tablewidth{#1} } ,
    unknown     .code:n =
      {
        \ClassError { htuthesis }
          { \string\htusetup\space 中没有名为 `\l_keys_key_str' 的项 }
          { 可用的项：title, title-en, student-id, school, major, grade, author, supervisor, date, keywords, keywords-en, table-width。 }
      } ,
  }
\NewDocumentCommand \htusetup { m } { \keys_set:nn { htuthesis/setup } { #1 } }
\ExplSyntaxOff

%% =====================================================================
%%  九、封面与声明页（规格书第 11 节）
%% =====================================================================
% 封面和声明页的页边距与正文不同，用 geometry 临时切换
\newcommand\htu@covergeometry{%
  \newgeometry{top=\htuP@covermargintop,bottom=\htuP@covermargintop,
    left=\htuP@covermarginleft,right=\htuP@covermarginright,
    headheight=\htuP@headheight,headsep=\htuP@headsep,footskip=\htuP@footskip}%
  \thispagestyle{htuempty}}
% 把盒子 #3 放到：首行基线距页面顶边 #2、左边缘距版心左边界 #1 的位置，不占空间
\newcommand\htu@coverat[3]{%
  \setbox\z@\hbox{#3}%
  \vbox to\z@{\kern\dimexpr#2-\htuP@covermargintop-\ht\z@\relax\hbox{\kern\dimexpr#1\relax\box\z@}\vss}\nointerlineskip}
% 校名框：细点线框，外沿 137.25bp × 66.75bp，点 0.75bp、间隔 0.75bp
\newcommand\htu@hdots{\hbox to137.25bp{\leaders\hbox to1.5bp{\vrule\@width.75bp\@height.75bp\@depth\z@\hss}\hfill
  \vrule\@width.75bp\@height.75bp\@depth\z@}}
\newcommand\htu@vdots{\vbox to65.25bp{\kern.75bp\leaders\vbox to1.5bp{\hrule\@width.75bp\@height.75bp\vss}\vfill}}
\newcommand\htu@namebox{%
  \vbox{\offinterlineskip\htu@hdots
    \hbox to137.25bp{\htu@vdots\hss
      \vbox to65.25bp{\hsize135.75bp\parindent\z@\kern10.2bp\centering\htuS@sihao\htu@hei
        \htu@strut{31.2}{14}河南师范大学\par\htu@strut{31.2}{14}\htu@typename\par\vss}%
      \hss\htu@vdots}%
    \htu@hdots}}
% 学号、信息栏的下划线：#1 宽度  #2 基线到线上沿  #3 内容（在线上居中）
\newcommand\htu@underline[3]{%
  \rlap{\vrule\@width#1\@height-\dimexpr#2\relax\@depth\dimexpr#2+.75bp\relax}\hbox to#1{\hss#3\hss}}
% 封面信息栏的一行：标签 75bp，下划线 217.5bp；内容过长时向上折行
\newcommand\htu@inforow[2]{%
  \hbox{\htu@strut{31.2}{15}\hbox to75bp{#1\hss}%
    \htu@underline{217.5bp}{2.2bp}{\parbox[b]{210bp}{\centering\baselineskip18bp #2\par}}}\nointerlineskip}

\newcommand\makecover{%
  \htu@covergeometry
  \begingroup\parindent\z@\normalfont\topskip\z@
  \vbox to\textheight{%
    % ① 左上校名框；右侧学号（宋体四号，下划线 94.5bp）
    \htu@coverat{-0.4bp}{130.9bp}{\htu@namebox}%
    \htu@coverat{280bp}{108.5bp}{\htuS@sihao\htu@song\hbox to44bp{学号：\hss}\htu@underline{94.5bp}{2.4bp}{\htu@studentid}}%
    % ② 论文题目：华文中宋 20bp 加粗，居中，折行行距 31.2bp。最多 4 行，不影响下面各项的位置
    \htu@coverat{0bp}{\htuP@covertitle}{\vtop{\hsize\textwidth\centering
      \fontsize{20bp}{31.2bp}\selectfont\htu@zhs\bfseries\htu@title\par}}%
    % ③ 信息栏：标签左边缘距版心 75bp，5 行 × 31.2bp
    \htu@coverat{75bp}{\htuP@coverinfo}{%
      \vtop{\htuS@xiaosan\htu@hei
        \htu@inforow{学院名称：}{\htu@school}%
        \htu@inforow{专业名称：}{\htu@major}%
        \htu@inforow{年级班别：}{\htu@grade}%
        \htu@inforow{姓　　名：}{\htu@author}%
        \htu@inforow{指导教师：}{\htu@supervisor}}}%
    % ④ 日期：宋体三号，居中
    \htu@coverat{0bp}{\htuP@coverdate}{\hbox to\textwidth{\hss\htuS@sanhao\htu@song\htu@date\hss}}%
    \vss}%
  \endgroup
  \restoregeometry}

% 声明页签名：左“学生签名：”右“指导教师签名：”，隔一行是“年　月　日”。
% #1 = 正文末行基线到签名行顶  #2 = 右侧日期的横向位置
\newcommand\htu@signrow[4]{\hbox to\textwidth{\rlap{\hskip#1\htu@strut{31.2}{14}#2}\hskip#3#4\hss}}
\newcommand\htu@signtable[2]{%
  \htu@vgapfrombase{#1}%
  \htu@signrow{28bp}{学生签名：}{280bp}{指导教师签名：}%
  \htu@vgap{31.2bp}%
  \htu@signrow{84bp}{年　月　日}{#2}{年　月　日}}

% #1 标题  #2 标题段后  #3 正文字号  #4 正文行距(bp 数值)  #5 签名表的两个参数  #6 正文（可含 \par）
\newcommand\htu@declpage[6]{%
  \htu@covergeometry
  \htu@centerhead{\htuS@sanhao\htu@hei}{31.2}{16}{36.5}{#1}{#2}%
  \begingroup\normalfont#3\htu@song\parindent 2em\relax
  \prevdepth\dimexpr#4bp-14bp\relax
  #6\par\htu@signtable#5\endgroup\clearpage}

\newcommand\makedeclaration{%
  \htu@declpage{原创性声明}{32.5bp}{\htuS@sihao}{31.2}{{110.8bp}{328.9bp}}{%
    本人郑重声明：所呈交的学位论文是在导师指导下，由本人开展的科学研究工作及获得的成果。除文中已经注明引用的内容外，本学位论文所使用数据、图片等无抄袭他人成果情况，本人对论文的内容和方法的真实性负全部责任。对本文的研究做出贡献的个人或集体，均已在文中以明确方式标明。本人承担学位论文原创性声明的法律责任。}%
  \htu@declpage{学位论文使用授权说明}{34.7bp}{\htuS@sihaofixed}{30}{{72.6bp}{307.9bp}}{%
    本人完全了解河南师范大学关于收集、保存、使用学位论文的规定，同意如下学位论文使用授权的相关内容：\par
    1.按照学校要求提交学位论文印刷本和电子版本，且二者内容一致；\par
    2.学校拥有学位论文的部分使用权，包括影印、缩印、数字化或其它复制手段保存论文，检索、查阅和借阅论文（保密期内的保密论文除外），以及按有关规定向国家有关部门或机构送交学位论文的复印件和电子版；\par
    3.在不以营利为目的前提下，学校可以复制论文的部分或全部内容用于学术活动。在一定条件下可以公布（包括刊登）论文的全部或部分内容。}%
  \restoregeometry}

%% =====================================================================
%%  十、中英文摘要、致谢（规格书 12）
%% =====================================================================
\newcommand\htu@kwline@cn{%
  \par\noindent\hskip 2em\relax{\htu@hei 关键词}：\htu@kw@cn\par}
\newcommand\htu@kwline@en{%
  \par\noindent\hskip 2em\relax{\bfseries Keywords}: \htu@kw@en\par}

\newenvironment{abstract}{%
  \clearpage
  \htu@centerhead{\htuS@xiaosan\htu@hei}{\htuP@chapskip}{15}{38}{\htu@title}{6bp}%   题目：黑体小三 1.5 倍，段后 6；基线 125.0bp
  \phantomsection\addcontentsline{toc}{chapter}{摘　要}%
  \htu@centerhead{\htuS@xiaosan\htu@hei}{19.45}{15}{12}{摘　要}{3bp}%     摘要标题：黑体小三单倍，段前 12、段后 3
  \@afterindenttrue\@afterheading}%
  {\htu@kwline@cn}
\DeclareRobustCommand\htu@tocabstract{{\bfseries Abstract}}   % 目录里的 Abstract：Times New Roman 加粗
\newenvironment{abstract*}{%
  \clearpage
  \htu@centerhead{\htuS@xiaosanen\bfseries}{\htuP@entitleskip}{15}{24.9}{\htu@title@en}{0bp}% 英文题目：小三加粗；基线 111.9bp
  \phantomsection\addcontentsline{toc}{chapter}{\texorpdfstring{\protect\htu@tocabstract}{Abstract}}%
  \htu@centerhead{\htuS@xiaosi\bfseries}{\htuP@enskip}{12}{0.4}{Abstract}{0bp}%      小四加粗
  \fontsize{12bp}{\htuP@enskip bp}\selectfont
  \prevdepth\dimexpr\htuP@enskip bp-12bp\relax
  \@afterindenttrue\@afterheading}%
  {\par\vskip1.3bp\htu@kwline@en}

\newenvironment{acknowledgements}{\htu@backtitle{致\htu@hs\htu@hs\htu@hs 谢}}{\par}
% 附录（选做，学院：“有需要可添加附录”）：黑体小三居中，另起一页，进目录，放在致谢之后。
% 用法：\begin{appendix} … \end{appendix}；内部可用 \section 分条，编号为 A.1、图A-1、表A-1（学院未规定，本模板自定）。
\renewenvironment{appendix}{%
  \htu@backtitle{附\htu@hs\htu@hs\htu@hs 录}%
  \renewcommand\thechapter{A}\renewcommand\theHchapter{A}%
  \setcounter{section}{0}\setcounter{figure}{0}\setcounter{table}{0}\setcounter{equation}{0}%
  \setcounter{lstlisting}{0}\setcounter{algorithm}{0}%
  \renewcommand\chapter{\ClassError{htuthesis}{附录里不要再写 \string\chapter}%
    {标题“附　录”已自动生成；内容要分条时用 \string\section。}}}%
  {\par}
% 致谢落款：第二行（年月于河南师范大学）右对齐；第一行姓名在它上方，右边缘距版心右边界 59.6bp
\newcommand\signature[2]{\par\begingroup\parindent\z@\raggedleft\noindent #1\hskip59.6bp\null\par\noindent #2\par\endgroup}

%% =====================================================================
%%  十一、数学、图、表、公式（规格书 7、8、9.1）
%% =====================================================================
\RequirePackage{amsmath}
\RequirePackage{unicode-math}
\htu@fontcmd\setmathfont{\htu@math@name}{\htu@math@opts}
\RequirePackage{graphicx}
\RequirePackage{xcolor}
\RequirePackage{array,booktabs,longtable,xltabular}   % xltabular：可跨页，且 X 列自动分摊宽度
\RequirePackage{collcell}                             % Y 列先量单元格宽度再决定居中还是左对齐

% 按章编号：图3-1、表3-1、(6-1)、代码5-1、算法5-1
\renewcommand\thefigure{\thechapter-\arabic{figure}}
\renewcommand\thetable{\thechapter-\arabic{table}}
\renewcommand\theequation{\thechapter-\arabic{equation}}
\@addtoreset{equation}{chapter}
\renewcommand\figurename{图}
\renewcommand\tablename{表}
% 公式单行最小行高 = 一个正文行：给每个行间公式加一根不可见撑杆
% 只给单行公式（equation、equation*、\[ \]）加撑杆。amsmath 的 align、gather、multline 等多行环境在 $$ 之后
% 必须紧接 \halign，插入任何内容都会报“Improper \halign inside $$'s”（v1.1 及以前这些环境都不能用），
% 所以按当前环境名跳过；它们的行高由 \baselineskip 与 \jot 决定。
\def\htu@nodispstrut{align,align*,alignat,alignat*,xalignat,xalignat*,xxalignat,flalign,flalign*,gather,gather*,multline,multline*}
\@for\htu@tmp:=\htu@nodispstrut\do{\expandafter\let\csname htu@nds@\htu@tmp\endcsname\@empty}
\everydisplay\expandafter{\the\everydisplay
  \ifcsname htu@nds@\@currenvir\endcsname\else
    \htu@bstrut{\htuP@bodyskip}{12}%
  \fi}

%% ---- 题注：宋体五号，单倍行距，居中；图题在图下方，表题在表上方；编号后一个空格 -----
\RequirePackage{caption}
\DeclareCaptionLabelFormat{htu}{#1#2}                % 标签与编号之间不写空格
\DeclareCaptionFont{htu}{\htuS@wuhao\htu@song\setbox\strutbox\hbox{\htu@strut{\htuP@tableskip}{10.5}}}
\DeclareCaptionLabelSeparator{htu}{\hskip.5em\relax}  % 编号与题名之间空半个字
% hypcap=false：figure/table 已改成原地盒子，caption 找不到浮动体起点，开着只会逐个报警告
\captionsetup{labelformat=htu,labelsep=htu,font=htu,justification=centering,singlelinecheck=false,parindent=0bp,hypcap=false}
\captionsetup[figure]{position=bottom,aboveskip=6.95bp,belowskip=0bp}  % 图底边到图题基线 17.45bp
\captionsetup[table]{position=top,skip=0bp}
% caption 宏包排 longtable 题注时，先按正文字号的 \strut 高度（0.7 × 正文行距）上移，再放题注（首行高 10.5bp），
% 结果表题偏高、贴近上面的正文；belowskip（题注在上方时加在题注之前）把两者的差补回来，使题注行恰好占一个五号行。
\captionsetup[longtable]{position=top,skip=0bp,belowskip=\dimexpr\htuP@bodyskip bp*7/10-10.5bp\relax}
\captionsetup[xltabular]{position=top,skip=0bp,belowskip=\dimexpr\htuP@bodyskip bp*7/10-10.5bp\relax}
\RequirePackage{subcaption}                          % 分图用 (a)(b)(c)
\captionsetup[subfigure]{labelformat=simple,labelsep=space,font=htu}
\renewcommand\thesubfigure{(\alph{subfigure})}

%% ---- 图：始终在当前位置（忽略 [htbp] 等可选参数）；图与图题不分页 ---------
\newsavebox\htu@figbox
\renewenvironment{figure}[1][]{%
  \htu@vgapfrombase{\htu@bodydepth}%
  % 必须用 \captionsetup{type=…}：只 \def\@captype 时，caption 不会载入 [figure]、[table] 的专用设置
  \captionsetup{type=figure}%
  \setbox\htu@figbox\vbox\bgroup
    \hsize\textwidth \linewidth\hsize \@parboxrestore \centering \parindent\z@
    \normalfont\htuS@wuhao}%
  {\par\egroup\nointerlineskip\box\htu@figbox\htu@aftergap{0bp}}
\renewenvironment{figure*}[1][]{\figure[]}{\endfigure}

%% ---- 三线表（表格跨页时重复表头，每页底部画底线；跨页用 longtable） -------
\setlength\heavyrulewidth{\htuP@heavyrule}   % 顶线、底线 1.5bp
\setlength\lightrulewidth{\htuP@lightrule}   % 栏目线 0.75bp
\setlength\abovetopsep{0bp}\setlength\belowbottomsep{0bp}
\setlength\aboverulesep{0bp}\setlength\belowrulesep{0bp}
\setlength\tabcolsep{5.4bp}                  % Word 默认单元格左右边距 108 twip
\setlength\LTpre{0bp}\setlength\LTpost{0bp}
% 列格式：c l r = 不折行的列；Y = 整张表一行放不下时折行并分摊剩余宽度：单元格一行放得下时居中，
% 要折行时整格左对齐（居中折行会让第二行只剩一两个字孤零零地居中）；X = 始终折行、始终左对齐；
% 需要固定宽度时才写 C{3cm}（居中）、L{3cm}（左对齐）、R{3cm}（右对齐）。
% Y 的实现：collcell 把单元格内容收下来，先在 \hbox 里量自然宽度（量的时候屏蔽 \label、\footnote 等副作用），
% 再按宽度选 \centering 或 \raggedright 正式排版。加权写法 >{\hsize=1.4\hsize}Y 中的 \hsize 赋值也会被收进
% 单元格内容，所以在量宽度的盒子里先执行它，再记下此时的 \hsize 作为比较基准。
\newcommand\htu@smartcell[1]{%
  \setbox\z@\hbox{\let\label\@gobble\let\footnote\@gobble\let\footnotemark\relax
    \let\index\@gobble\let\phantomsection\relax #1\xdef\htu@cellhsize{\the\hsize}}%
  \ifdim\wd\z@>\htu@cellhsize\relax \raggedright\else\centering\fi
  #1}
\newcolumntype{Y}{>{\collectcell\htu@smartcell}X<{\endcollectcell}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
% 表头行的拆分：先在花括号内按 & 切开（花括号内的 & 只是普通记号，不会误触发列模板），
% 结果存进全局宏，再在对齐层展开。每个单元格套黑体；\multicolumn 单元格另行处理。
\let\htu@nil\relax
\def\htu@headtest#1\relax\htu@end{\htu@headtestb#1\htu@nil\htu@nil\htu@end}
% 条件在展开时就完全结束（\expandafter…\fi），单元格开头不会残留 \fi——Y 列用 collcell 收集单元格内容时需要这一点
\def\htu@headtestb#1#2\htu@end{\ifx\multicolumn#1\expandafter\@firstoftwo\else\expandafter\@secondoftwo\fi
  {\multicolumn#2}{{\htu@hei #1#2}}}
\def\htu@headscan#1&#2\htu@fin{%
  \xdef\htu@headrowtmp{\unexpanded\expandafter{\htu@headrowtmp}\unexpanded{\htu@headtest#1\relax\htu@end}}%
  \def\htu@tmp{#2}\ifx\htu@tmp\@empty\else
    \xdef\htu@headrowtmp{\unexpanded\expandafter{\htu@headrowtmp}&}\htu@headscan#2\htu@fin\fi}
\newcommand\htu@headrow[1]{%
  % 保存“当前的” \multicolumn（xltabular/tabularx 会把它换成自己的版本，不能写死成 LaTeX 原版），再包一层黑体
  % 赋值必须放在 \noalign 里：写在外面会先开始第一个单元格，首格是 \multicolumn 时就报“Misplaced \omit”
  \noalign{%
    \global\let\htu@saved@mc\multicolumn
    \gdef\multicolumn##1##2##3{\htu@saved@mc{##1}{##2}{\htu@hei ##3}}%
    \gdef\htu@headrowtmp{}%
    \htu@headscan#1&\htu@fin}%
  \htu@headrowtmp
  \global\let\multicolumn\htu@saved@mc}
% 表头行：黑体五号。\htuhead{字段 & 类型 & 说明}；首页、续页、每页底线都在这里设好
\newcommand\htuhead[1]{%
  \toprule\htu@headrow{#1}\\\midrule\endfirsthead
  \toprule\htu@headrow{#1}\\\midrule\endhead
  \bottomrule\endfoot
  \bottomrule\endlastfoot}
%% ---- 表格宽度 ------------------------------------------------------------
% \begin{htutable}[width=…]：full（默认，与版心等宽）| auto（按内容）| 0～1 的小数（占版心的比例）| 长度。
% 做法：先把整张表按“全部不折行”试排一次，量出自然宽度，再分两种情况——
%   ① 放得下：不折行，把富余宽度平均加到每一列的左右边距（\tabcolsep）上，各列均匀铺开，用 longtable 排；
%   ② 放不下：有 Y 列就由 xltabular 让 Y 列折行；没有 Y 列则保持自然宽度并给出警告。
% 含 X 列，或用 >{\hsize=…}Y 手工加权的表，视为使用者自己控制列宽，不试排，直接走 xltabular。
\newif\ifhtu@tab@auto
\newif\ifhtu@tab@wrap
\newif\ifhtu@tab@hasY
\newdimen\htu@tab@target
\newdimen\htu@tab@wd
\newdimen\htu@tab@wdref
\newsavebox\htu@tab@box
\ExplSyntaxOn
\keys_define:nn { htuthesis/table }
  {
    width   .code:n = { \def\htu@tab@spec{#1} } ,
    unknown .code:n =
      {
        \ClassError { htuthesis }
          { htutable~的方括号里没有名为~`\l_keys_key_str'~的项 }
          { 只能写~width=full、width=auto、width=0.8、width=300bp~这几种；表格始终在当前位置，不需要写~[htbp]。 }
      } ,
  }
% 把 \htu@tab@spec 换算成目标宽度 \htu@tab@target
\cs_new_protected:Npn \htu@tab@parsewidth
  {
    \htu@tab@autofalse
    \htu@tab@target\textwidth
    \str_case:VnF \htu@tab@spec
      { { full } { } { auto } { \htu@tab@autotrue } }
      {
        \regex_match:nVTF { \A \d* \.? \d+ \Z } \htu@tab@spec
          { \dim_set:Nn \htu@tab@target { \htu@tab@spec \textwidth } }
          { \dim_set:Nn \htu@tab@target { \htu@tab@spec } }
        \bool_lazy_and:nnF
          { \dim_compare_p:nNn \htu@tab@target > \c_zero_dim }
          { \dim_compare_p:nNn \htu@tab@target < { \textwidth + 0.01pt } }
          {
            \ClassWarning { htuthesis }
              { 表格宽度~width=\htu@tab@spec \space 不在~0~到版心宽度之间，已改为与版心等宽 }
            \htu@tab@target\textwidth
          }
      }
  }
\cs_generate_variant:Nn \regex_match:nnTF { nV }
\cs_new_protected:Npn \htu@tab@options #1
  {
    \let\htu@tab@spec\htuP@tablewidth
    \keys_set:nn { htuthesis/table } { #1 }
    \htu@tab@parsewidth
  }
\cs_new_protected:Npn \htu@tab@ifhsize #1
  { \str_if_in:nnTF { #1 } { \hsize } }
\ExplSyntaxOff
% 展开列格式（*{3}{c} 也会展开），看有没有 X、Y；有 X 时直接置 wrap。只展开，不排版。
\newcommand\htu@tab@scan[1]{%
  \global\htu@tab@hasYfalse
  \begingroup
    \def\NC@rewrite@X{\global\htu@tab@wraptrue\NC@find l}%
    \def\NC@rewrite@Y{\global\htu@tab@hasYtrue\NC@find c}%
    \@temptokena{#1}\@tempswatrue
    \@whilesw\if@tempswa\fi{\@tempswafalse\the\NC@list}%
  \endgroup}
% 试排：用当前的 \tabcolsep 把整张表排进盒子，宽度存入 \htu@tab@wd。结果不输出，所以屏蔽写文件、
% 标签、锚点、脚注正文和计数器变化；longtable 专用命令换成空操作。
% Y 列里若有强制换行（\newline、\linebreak、空行），不能压成一行，置 wrap 交给 xltabular。
\newcommand\htu@tab@measure[2]{%
  \savecounters@
  \setbox\htu@tab@box\hbox{%
    \@fileswfalse
    \let\label\@gobble \let\index\@gobble \let\phantomsection\relax
    \renewcommand\footnotemark[1][]{\def\@thefnmark{\htu@circled{1}}\@makefnmark}%
    \renewcommand\footnote[2][]{\footnotemark}%
    \def\NC@rewrite@Y{\NC@find >{\htu@tab@trialcell}c}%
    \def\htuhead##1{\htu@headrow{##1}\\}%
    \let\endfirsthead\@empty \let\endhead\@empty \let\endfoot\@empty \let\endlastfoot\@empty
    \def\newpage{\noalign{}}%
    \def\pagebreak{\noalign{\ifnum`}=0\fi\@testopt\htu@tab@nobreak4}\let\nopagebreak\pagebreak
    \begin{tabular}{#1}#2\end{tabular}}%
  \restorecounters@
  \htu@tab@wd\wd\htu@tab@box}
\def\htu@tab@nobreak[#1]{\ifnum`{=0\fi}}
\newcommand\htu@tab@trialcell{%
  \renewcommand\linebreak[1][]{\global\htu@tab@wraptrue}%
  \let\newline\linebreak \let\par\linebreak}
% 把 \tabcolsep 调到表宽恰为 \htu@tab@target。表宽对 \tabcolsep 是分段线性的（跨列单元格会造成折点），
% 斜率 = 参与伸缩的边距个数，用“\tabcolsep 加 1pt 再量一次”得到；没有折点时一步到位，否则迭代几次。
\newcommand\htu@tab@stretch[2]{%
  \@tempcnta\z@
  \@tempswatrue
  \@whilesw\if@tempswa\fi{%
    \htu@tab@wdref\htu@tab@wd
    \advance\tabcolsep\p@ \htu@tab@measure{#1}{#2}\advance\tabcolsep-\p@
    \@tempcntb\numexpr(\htu@tab@wd-\htu@tab@wdref)/\p@\relax
    \ifnum\@tempcntb>\z@
      \advance\tabcolsep\dimexpr(\htu@tab@target-\htu@tab@wdref)/\@tempcntb\relax
      \htu@tab@measure{#1}{#2}%
      \advance\@tempcnta\@ne
      \ifdim\dimexpr\htu@tab@wd-\htu@tab@target\relax<.02\p@
        \ifdim\dimexpr\htu@tab@target-\htu@tab@wd\relax<.02\p@ \@tempswafalse\fi\fi
      \ifnum\@tempcnta>5 \@tempswafalse\fi
    \else \@tempswafalse\fi}}                   % 边距全被 @{} 去掉，无从伸缩：保持自然宽度
% #1 选项  #2 表题（警告里用）  #3 列格式  #4 表体
\newcommand\htu@tab@prepare[4]{%
  \htu@tab@options{#1}%
  \global\htu@tab@wrapfalse
  \htu@tab@scan{#3}%
  \htu@tab@ifhsize{#3}{\global\htu@tab@wraptrue}{}%
  \ifhtu@tab@wrap\else
    \htu@tab@measure{#3}{#4}%
    \ifhtu@tab@wrap\else
      \ifdim\htu@tab@wd>\htu@tab@target
        \ifhtu@tab@hasY \global\htu@tab@wraptrue
        \else
          \ClassWarning{htuthesis}{表格“#2”的内容宽 \the\numexpr\dimexpr\htu@tab@wd\relax/65782\relax bp，%
            超过允许的 \the\numexpr\dimexpr\htu@tab@target\relax/65782\relax bp。\MessageBreak
            请把文字最多的那一列的列字母改成 Y（自动换行），或调大 width}%
        \fi
      \else
        \ifhtu@tab@auto\else\htu@tab@stretch{#3}{#4}\fi
      \fi
    \fi
  \fi}
% 表题行 + 表体。表题之后的各行（表头、表体，含跨页重复的表头）改用居中撑杆：文字在行内上下居中。
% 数组的行撑杆 \@arstrutbox 在每个单元格排版时才取用，所以在这里换掉即可只影响表题以下的行。
\newcommand\htu@tab@body[3]{%
  \caption{#1}\label{#2}\\
  \noalign{\global\setbox\@arstrutbox\hbox{\htu@cstrut{\htuP@tableskip}{10.5}}}%
  #3}
% \begin{htutable}[width=…]{表题}{标签}{列格式}  ……  \end{htutable}
% 用 xparse 的 +b 把整个表体当作参数收下来（试排需要），再在里面完整地写 \begin{…}…\end{…}：
% xltabular 自己截获 \end{…}，直接套在 \newenvironment 的前后代码里会让环境栈不平衡。
\NewDocumentEnvironment{htutable}{O{} m m m +b}{%
  \htu@vgapfrombase{\htu@bodydepth}%          正文基线到题注基线 21.85bp
  \begingroup\normalfont\htuS@wuhao\htu@song
  \setbox\strutbox\hbox{\htu@strut{\htuP@tableskip}{10.5}}%     表题行
  \htu@tab@prepare{#1}{#2}{#4}{#5}%
  \ifhtu@tab@wrap\expandafter\@firstoftwo\else\expandafter\@secondoftwo\fi
    {\begin{xltabular}{\htu@tab@target}{#4}\htu@tab@body{#2}{#3}{#5}\end{xltabular}}%
    {\def\NC@rewrite@Y{\NC@find c}%                整张表都放得下，Y 列不需要折行，按居中列排
     \begin{longtable}{#4}\htu@tab@body{#2}{#3}{#5}\end{longtable}}%
  \endgroup\htu@aftergap{\htuP@tableafter}}{}
% 图表注：宋体五号，单倍行距，首行缩进 2 字。紧跟在图题或表格底线之后；表注之后空一行
\newcommand\htunote[1]{\par
  \@tempdima\z@ \ifdim\lastskip=\htuP@tableafter\relax \vskip-\lastskip \@tempdima14bp\relax\fi
  \nointerlineskip
  \begingroup\parindent21bp\normalfont\htuS@wuhao\htu@song
  \indent\htu@strut{\htuP@tableskip}{10.5}#1\htu@strut{\htuP@tableskip}{10.5}\par\endgroup\htu@aftergap{\@tempdima}}
% 标准 table + tabular 写法也保持“当前位置”（不能跨页；长表请用 htutable）
\renewenvironment{table}[1][]{%
  \htu@vgapfrombase{\htu@bodydepth}\captionsetup{type=table}%
  \setbox\htu@figbox\vbox\bgroup\hsize\textwidth\linewidth\hsize\@parboxrestore\centering\parindent\z@
  \normalfont\htuS@wuhao\setbox\strutbox\hbox{\htu@cstrut{\htuP@tableskip}{10.5}}}%
  {\par\egroup\nointerlineskip\box\htu@figbox\htu@aftergap{\htuP@tableafter}}

%% =====================================================================
%%  十二、列项、脚注
%% =====================================================================
\RequirePackage{enumitem}
% “（1）”从首行缩进 24bp 处开始，编号后直接接文字；折行回到左边界
\setlist[enumerate,1]{label=（\arabic*）,leftmargin=0bp,labelindent=2em,itemindent=*,
  labelsep=0bp,align=left,itemsep=0bp,topsep=0bp,parsep=0bp,partopsep=0bp}
% 无序列表：圆点从首行缩进处开始，文字在圆点起点右侧 18bp（网络工程版第 2 章的写法）
\setlist[itemize,1]{label=\hbox to12bp{\hss\htu@songface\symbol{"2022}\hss},leftmargin=0bp,labelindent=2em,itemindent=*,
  labelsep=6bp,align=left,itemsep=0bp,topsep=0bp,parsep=0bp,partopsep=0bp}

% 脚注：圈码 ①②③，每页重新编号；文本宋体小五 12bp
% book 类让脚注计数器随 \chapter 清零；内核清零时会多调用一次 \stepcounter，被 perpage 当成一个脚注，
% 结果每章首页的第一个脚注从 ② 开始。脚注已按页重编，不需要随章清零，去掉这层关系。
\counterwithout*{footnote}{chapter}
\RequirePackage{perpage}
\MakePerPage{footnote}
\newcommand\htu@circled[1]{{\htu@songface\symbol{\numexpr"245F+#1\relax}}}
\renewcommand\thefootnote{\htu@circled{\arabic{footnote}}}
\renewcommand\@makefntext[1]{\parindent\z@\noindent\@makefnmark\ #1}

%% =====================================================================
%%  十三、代码清单（规格书 9.2）：listings，不用 minted；可跨页
%% =====================================================================
\RequirePackage{listings}
\renewcommand\lstlistingname{代码}
% listings 在 \begin{document} 时才建立 lstlisting 计数器，所以编号格式在 \AtBeginDocument 里设置（见文件末尾）
\captionsetup[lstlisting]{position=top,skip=3bp,aboveskip=3bp,belowskip=0bp}
\AfterEndEnvironment{lstlisting}{\htu@aftergap{8bp}}
\lstset{%
  basicstyle=\fontsize{9bp}{12bp}\selectfont\ttfamily,
  captionpos=t, numbers=none,
  frame=single, framerule=\htuP@coderule, rulecolor=\color[HTML]{808080},
  % 框线外沿与版心左右边界对齐（与三线表、算法框同宽），代码文字向内缩进 框线粗 + 框距 = 4.5bp
  framesep=\htuP@codesep,
  xleftmargin=\dimexpr\htuP@coderule+\htuP@codesep\relax, xrightmargin=\dimexpr\htuP@coderule+\htuP@codesep\relax,
  framexleftmargin=0bp, framexrightmargin=0bp,
  framextopmargin=0bp, framexbottommargin=0bp,
  aboveskip=0bp, belowskip=0bp, lineskip=0bp,
  columns=fullflexible, keepspaces=true, tabsize=4, showstringspaces=false,
  breaklines=true, breakatwhitespace=false,
  upquote=false}
% 注意：不要再写 flexiblecolumns=false——它等于 columns=fixed，会覆盖上面的 fullflexible，
% 让每个汉字占两个等宽列，中文注释被拉成“必 填 项 校 验”。
% 没写 caption 的代码框：框前空 6bp（同算法框），否则框线直接贴着上一行正文的字脚；位于页首时自动去掉。
% listings 画上框线时会把框线盒子紧接在上一行的下沿之后，中间只留 \lineskip（本模板为 0），
% 所以这里只在无题注时把 \lineskip 临时设为 6bp；listings 画完上框线后会自己把 \lineskip 清零。
% 有 caption 时间距由题注负责，这里不动。
\lst@AddToHook{PreInit}{\lst@ifdisplaystyle\ifx\lst@caption\@empty\lineskip6bp\relax\fi\fi}

%% =====================================================================
%%  十四、算法伪代码（规格书 9.3）：三线框，可跨页
%%  内容用 algpseudocode 的 \State \If \ForAll … \EndFor …；框与题名由本环境生成。
%% =====================================================================
\RequirePackage{algpseudocode}
\newcounter{algorithm}[chapter]
\renewcommand\thealgorithm{\thechapter-\arabic{algorithm}}
\newcommand*\algorithmname{算法}
\algrenewcommand\algorithmicforall{\textbf{for each}}  % “for each … do”
\algrenewcommand\algorithmicrequire{输入：}             % 规格书 6.4：宋体五号，不加粗（宋体无粗体，加粗会触发字体替换警告）
\algrenewcommand\algorithmicensure{输出：}
\algrenewcommand\algorithmicindent{21bp}                  % 每深一层右移 21bp（2 个五号字）
\algrenewcommand\alglinenumber[1]{{\fontsize{9bp}{16bp}\selectfont\rmfamily\upshape\mdseries #1:}}

% 输入/输出行：不编号，“输入：”占 3 个五号字宽（31.5bp），折行与标签后的文字对齐。
% 几何：列表左边距 = 3bp(框内左边距) + 31.5bp = 34.5bp，首行向左缩回 31.5bp 放标签，折行自然落在 34.5bp。
% 带编号的行再右移 4.5bp（\ALG@tlm 的初值），文字起点 = 34.5 + 4.5 = 39bp = 3 + 36。
% 不要在这里用 \parshape：它在段末被清零后不会恢复列表缩进，会让其后所有行丢失缩进。
\def\htu@alg@inout#1{%
  \item[]\hskip-31.5bp\hbox to 31.5bp{\htu@bstrut{16}{10.5}#1\hss}\ignorespaces}
\algrenewcommand\Require{\htu@alg@inout{\algorithmicrequire}}
\algrenewcommand\Ensure{\htu@alg@inout{\algorithmicensure}}

% algorithmic 环境的副本：行号右对齐于 18bp 处、文字起点 36bp（均再加框内左边距 3bp）
\newenvironment{htu@algorithmic}{%
  \edef\ALG@numberfreq{1}%
  \def\@currentlabel{\theALG@line}%
  \setcounter{ALG@line}{0}\setcounter{ALG@rem}{0}%
  \let\\\algbreak
  \expandafter\edef\csname ALG@currentblock@\theALG@nested\endcsname{0}%
  \expandafter\let\csname ALG@currentlifetime@\theALG@nested\endcsname\relax
  \begin{list}{\ALG@step}{%
    \rightmargin 3bp \itemsep\z@ \itemindent\z@ \listparindent\z@
    \partopsep\z@ \parskip\z@ \parsep\z@ \topsep\z@
    \labelsep 13.5bp \labelwidth 21bp \leftmargin 34.5bp   % 行号右边缘在 34.5−13.5=21bp(=3+18)处
    \ALG@tlm 4.5bp}%
  \setcounter{ALG@nested}{0}%
  \ALG@beginalgorithmic}%
  {\ALG@closeloops
   \expandafter\ifnum\csname ALG@currentblock@\theALG@nested\endcsname=0\relax\else
     \PackageError{htuthesis}{算法中有未闭合的块（缺少 \string\EndFor / \string\EndIf 等）}{}\fi
   \ALG@endalgorithmic
   \end{list}}
\algrenewcommand\alglinenumber[1]{\htu@bstrut{16}{10.5}{\fontsize{9bp}{16bp}\selectfont\rmfamily\upshape\mdseries #1:}}

\newcommand\htu@alg@top[1]{%
  \nointerlineskip
  \hrule\@height\htuP@heavyrule\@width\textwidth
  \nobreak\vskip 2bp\nobreak
  {\parindent\z@\leftskip 3bp\rightskip 3bp plus 1fil
   \htu@bstrut{16}{10.5}\algorithmname\thealgorithm\ #1\par}%
  \nobreak\vskip 2bp\nobreak
  \hrule\@height\htuP@lightrule\@width\textwidth
  \nobreak\vskip 2bp\nobreak}
\newcommand\htu@alg@bottom{\nobreak\vskip 2bp\hrule\@height\htuP@heavyrule\@width\textwidth}
% \begin{algorithm}{题名}{标签} … \end{algorithm}
% 框前空 6bp（同图、表、代码题的段前），否则上一行正文的字脚紧贴上线；位于页首时自动去掉
\newenvironment{algorithm}[2]{%
  \par\htu@vgap{6bp}\refstepcounter{algorithm}\label{#2}%
  \begingroup\normalfont\htuS@algo\htu@song
  \@beginparpenalty\@M \@endparpenalty\@M \@itempenalty\z@
  \lineskiplimit-1000bp\relax            % 固定值行距：行内有下标等较深内容时也不撑开 16bp
  \htu@alg@top{#1}%
  \begin{htu@algorithmic}}%
  {\end{htu@algorithmic}\htu@alg@bottom\endgroup\htu@aftergap{8bp}}

%% =====================================================================
%%  十五、参考文献（规格书第 10 节）：GB/T 7714—2015 顺序编码制，BibTeX + gbt7714
%% =====================================================================
% 不传 super：gbt7714 默认即上标顺序编码。super 在 3.x 中已废弃，3.0.1 的兼容分支里残留了未定义的 \foo，
% 传入即报“gbt7714.sty:1028: Undefined control sequence”。
\RequirePackage[sort&compress]{gbt7714}
% gbt7714 3.x 的 gbt7714-numerical 已改指 GB/T 7714—2025，须显式选 2015 版；2.x 没有该名称，仍用 gbt7714-numerical（即 2015 版）。
% 3.x 的默认值与规格书第 10 节不同，这里改回：引用与列表标点用半角，期刊名保留原大小写，连续 3 篇及以上才写成 [1-3]。
\@ifundefined{bibstyle@gbt7714-2015-numeric}
  {\def\htu@bibstyle{gbt7714-numerical}}
  {\def\htu@bibstyle{gbt7714-2015-numeric}%
   \@ifundefined{gbtsetup}{}{\gbtsetup{citepunct=half,bibpunct=half,sentencecasejournal=false,mincompress=3}}}
\renewcommand\bibsection{\htu@backtitle{参考文献}}
\renewcommand\bibfont{\normalfont\htuS@wuhao     % 宋体五号，单倍行距，两端对齐
  \ifvmode\prevdepth\dimexpr\htuP@tableskip bp-10.5bp\relax\fi}
\setlength\bibsep{0bp}
% 条目：顶格，序号后空一格接文字，折行也回到左边界（学院模板没有悬挂缩进）
\renewcommand\NAT@bibsetnum[1]{%
  \setlength\labelwidth{0bp}\setlength\labelsep{0bp}\setlength\leftmargin{0bp}%
  \setlength\itemindent{0bp}\setlength\itemsep{0bp}\setlength\parsep{0bp}%
  \setlength\listparindent{0bp}\setlength\topsep{0bp}\setlength\partopsep{0bp}%
  \def\makelabel##1{##1\hskip.5em\relax}}
% 序号作句子成分时不用上标：用 \htucite{key}，输出“[1]”。
% 注意：natbib 的 \citenum 在 super 模式下会在数字前加一个空格和 1pt 的 \kern，
% 直接写 [\citenum{key}] 会得到“[ 1]”；\htucite 在局部去掉这两样（真实 gbt7714 环境下请再核对一次宽度）。
\newcommand\htucite[1]{[{\let\NAT@spacechar\@empty\kern-\p@\citenum{#1}}]}  % -1pt 抵消 \NAT@citesuper 里写死的 \kern\p@

%% =====================================================================
%%  十六、交叉引用命令：输出带标签的完整写法
%% =====================================================================
% 用 \mbox 包住：“表”和“4-1”之间不会被拆到两行
\newcommand\figref[1]{\mbox{图\ref{#1}}}
\newcommand\tabref[1]{\mbox{表\ref{#1}}}
\newcommand\coderef[1]{\mbox{代码\ref{#1}}}
\renewcommand\algref[1]{\mbox{算法\ref{#1}}}
\newcommand\Eqref[1]{\mbox{式\eqref{#1}}}          % amsmath 的 \eqref 只输出“(6-1)”，\Eqref 输出“式(6-1)”

%% =====================================================================
%%  十七、PDF 超链接与元数据
%% =====================================================================
\RequirePackage[unicode,hidelinks,bookmarksnumbered,bookmarksopen=false,
  plainpages=false,pdfpagelabels,hyperfootnotes=false]{hyperref}
\RequirePackage{xurl}

\AtBeginDocument{%
  \pagenumbering{alph}% 封面、声明页用小写字母编号（不显示），避免与正文页码重名
  \bibliographystyle{\htu@bibstyle}% 学生不用再写
  \let\bibliographystyle\@gobble
  \renewcommand\bibsection{\htu@backtitle{参考文献}}%
  \let\@bibsetup\NAT@bibsetnum
  \pdfstringdefDisableCommands{\let\\\space\let\htu@hs\space}%
  \hypersetup{pdftitle={\htu@title},pdfauthor={\htu@author},
    pdfsubject={河南师范大学\htu@typename},pdfcreator={XeLaTeX + htuthesis}}}
% 代码编号“代码5-1”每章重置：listings 在 \begin{document} 时才建立计数器，故放在 begindocument/end 钩子里（晚于所有 \AtBeginDocument 代码）
\AddToHook{begindocument/end}{%
  \gdef\thelstlisting{\thechapter-\arabic{lstlisting}}%
  % ctex 默认会对文档加 \linespread（倍数行距），规格书禁止；这里还原为 1，行距只由 \fontsize 的固定值决定
  \def\baselinestretch{1}\normalsize}
\endinput
