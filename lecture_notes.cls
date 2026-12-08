\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{qutnotes}[2026 Teaching notes template]

\LoadClass[11pt]{article}

% -----------------------------
% PACKAGES (from template.tex)
% -----------------------------
\RequirePackage{enumitem,amsmath,amssymb,graphicx}
\RequirePackage{mathtools,amsthm}
\RequirePackage{caption}
\RequirePackage{subcaption}
\RequirePackage{hyperref}
\RequirePackage[dvipsnames]{xcolor}
\RequirePackage{siunitx}
\RequirePackage{fancyhdr}
\RequirePackage{xcolor}
\RequirePackage[table]{xcolor}
\RequirePackage{listings}
\RequirePackage[a4paper,top=1in,bottom=1in,left=1in,right=1in]{geometry}
\RequirePackage{tabularx}
\RequirePackage[backend=biber,style=numeric,doi=false,url=false,isbn=false]{biblatex}
\RequirePackage{tikz}
\RequirePackage{circuitikz}
\RequirePackage{pgfplots}
\RequirePackage{array}
\RequirePackage{setspace}
\RequirePackage{IEEEtrantools}
\RequirePackage{booktabs}
\RequirePackage{threeparttable}
\RequirePackage[most]{tcolorbox}
\RequirePackage{fontawesome5}
\RequirePackage{empheq}
\RequirePackage{float}



\newcommand{\about}{$\sim$}
\newcommand{\circnum}[1]{\tikz[baseline=(char.base)]{\node[shape=circle,draw,inner sep=1pt] (char) {#1};}}

\renewcommand{\arraystretch}{2.0}
% \geometry{margin=1.5cm}
\newcolumntype{Y}{>{\raggedright\arraybackslash}m{\hsize}}

\pgfplotsset{compat=1.18}
\usetikzlibrary{positioning,arrows.meta,calc,pgfplots.fillbetween}

% -----------------------------
% COURSE METADATA COMMANDS
% -----------------------------
\newcommand{\class}{}
\newcommand{\yr}{}
\newcommand{\sem}{}
\newcommand{\InstructorFull}[1]{#1}
\newcommand{\InstructorShort}[1]{#1}

\newcommand{\course}[1]{\renewcommand{\class}{#1}}
\newcommand{\yearofcourse}[1]{\renewcommand{\yr}{#1}}
\newcommand{\semester}[1]{\renewcommand{\sem}{#1}}
\newcommand{\instructor}[1]{\renewcommand{\InstructorFull}{#1}}
\newcommand{\instructorshort}[1]{\renewcommand{\InstructorShort}{#1}}

% -----------------------------
% HEADER STYLE
% -----------------------------
\fancypagestyle{plain}{
  \fancyhf{}
  \fancyhead[L]{\class}
  \fancyhead[C]{\yr{se}\sem}
  \fancyhead[R]{\InstructorShort}
}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\class}
\fancyhead[C]{\yr{se}\sem}
\fancyhead[R]{\InstructorShort}

% -----------------------------
% THEOREMS
% -----------------------------
\newtheorem{theorem}{Theorem}
\newtheorem{lemma}{Lemma}
\theoremstyle{definition}
\newtheorem{definition}{Definition}
\newtheorem{problem}{Problem}

% -----------------------------
% CODE BLOCK STYLE
% -----------------------------
\lstdefinestyle{mystyle}{
  backgroundcolor=\color{gray!10},
  basicstyle=\ttfamily\small,
  frame=single,
  rulecolor=\color{black!30},
  breaklines=true,
  columns=fullflexible
}
\lstset{style=mystyle}

% -----------------------------
% EXERCISE ENVIRONMENT
% -----------------------------
\newcounter{exercise}
\renewcommand{\theexercise}{\arabic{exercise}}
\newcommand{\exercise}[1]{%
  \refstepcounter{exercise}
  \par\bigskip
  \noindent\textbf{\Large Exercise \theexercise{:~#1}}\par
  \medskip
}

% -----------------------------
% REFLECTION BOX
% -----------------------------
\tcbset{
  reflectbox/.style={
    enhanced,
    sharp corners,
    colback=blue!5!white,
    colframe=blue!30!black,
    boxrule=0.4pt,
    left=6pt,right=6pt,top=4pt,bottom=4pt,
    before skip=8pt,after skip=8pt,
    fonttitle=\bfseries,
    title={\faLightbulb\ Question},
  }
}

% -----------------------------
% BIBLIOGRAPHY COMMAND
% -----------------------------
\newcommand{\addrefs}[1]{\addbibresource{#1}}

% -----------------------------
% EXAMPLE ENVIRONMENT
% -----------------------------
\newcounter{example}
\renewcommand{\theexample}{\arabic{example}}

\tcbset{
  examplebox/.style={
    enhanced,
    breakable,
    sharp corners,
    colback=black!3!white,
    colframe=black!60,
    boxrule=0.6pt,
    leftrule=3pt,
    left=6pt, right=6pt, top=4pt, bottom=4pt,
    before skip=10pt, after skip=10pt,
    fonttitle=\bfseries,
    attach boxed title to top left={yshift=-2mm, xshift=4mm},
    boxed title style={
      sharp corners,
      colback=black!60,
      colframe=black!60,
      boxrule=0pt,
      left=4pt, right=4pt, top=2pt, bottom=2pt,
    },
    coltitle=white,
  }
}

\newenvironment{example}[2][Example]{%
  \refstepcounter{example}%
  \begin{tcolorbox}[examplebox,
    title={#1 \theexample\ifx&#2&\else: #2\fi}]%
}{%
  \end{tcolorbox}%
}