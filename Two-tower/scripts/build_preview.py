"""把 docs/ 下的 Markdown 文档转成可以直接用浏览器打开的预览页。

做什么
    每个 .md 生成一个同名的 .html，放在 preview/ 目录。预览页在浏览器里渲染
    Markdown、公式（KaTeX）和 mermaid 图，并在页面顶部报告渲染失败的公式和图的数量。
    用来在提交前检查"公式和图能不能渲染"，不代替对内容的核对。

怎么跑
    python scripts/build_preview.py            # 转换 docs/ 下全部 .md 和根目录的 README.md、AGENTS.md
    python scripts/build_preview.py docs/FORMULATION.md

依赖
    脚本本身只用标准库。预览页打开时要联网，从公共 CDN 加载 marked、KaTeX 和 mermaid。

注意
    preview/ 是生成物，不进 Git（写进 .gitignore）。GitHub 和飞书有自己的渲染器，
    个别写法的显示效果可能与预览页不同。
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "preview"

TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
body{font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif;font-size:15px;line-height:1.7;color:#1f2328;background:#fff;margin:0}
main{max-width:980px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:26px;border-bottom:1px solid #d8dee4;padding-bottom:8px}
h2{font-size:20px;border-bottom:1px solid #d8dee4;padding-bottom:6px;margin-top:40px}
h3{font-size:16px;margin-top:28px}
table{border-collapse:collapse;margin:12px 0;display:block;overflow-x:auto;max-width:100%}
th,td{border:1px solid #d0d7de;padding:6px 10px;vertical-align:top;text-align:left}
th{background:#f6f8fa;font-weight:600}
code{font-family:Consolas,"JetBrains Mono",monospace;font-size:.92em;background:#f3f4f6;padding:1px 4px;border-radius:4px}
pre{background:#f6f8fa;padding:12px;border-radius:6px;overflow-x:auto}
pre code{background:none;padding:0}
blockquote{border-left:3px solid #d0d7de;margin:12px 0;padding:2px 14px;color:#57606a}
.fig{border:1px solid #d8dee4;border-radius:8px;padding:12px;margin:14px 0;overflow-x:auto;text-align:center}
.fig svg{max-width:100%;height:auto}
.katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0}
#report{position:sticky;top:0;z-index:5;background:#fff8c5;border-bottom:1px solid #d4a72c;padding:6px 20px;font-size:13px}
#report.ok{background:#dafbe1;border-color:#4ac26b}
#report.bad{background:#ffebe9;border-color:#ff8182}
.err{color:#cf222e;font-family:Consolas,monospace;font-size:13px;white-space:pre-wrap;text-align:left}
</style></head>
<body>
<div id="report">正在加载渲染库…</div>
<main id="doc"></main>
<script id="src" type="application/json">__JSON__</script>
<script>
const LIBS = {
  marked: ["https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js",
           "https://unpkg.com/marked@12.0.2/marked.min.js",
           "https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"],
  katex:  ["https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js",
           "https://unpkg.com/katex@0.16.11/dist/katex.min.js",
           "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.js"],
  mermaid:["https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js",
           "https://unpkg.com/mermaid@11.4.1/dist/mermaid.min.js",
           "https://cdnjs.cloudflare.com/ajax/libs/mermaid/11.4.1/mermaid.min.js"],
};
const CSS = ["https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css",
             "https://unpkg.com/katex@0.16.11/dist/katex.min.css",
             "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.css"];

function loadScript(url){
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = url; s.onload = resolve; s.onerror = () => { s.remove(); reject(new Error(url)); };
    document.head.appendChild(s);
  });
}
async function loadFirst(urls){
  for (const u of urls){ try { await loadScript(u); return u; } catch (e) {} }
  throw new Error("加载失败：" + urls[0]);
}
function loadCss(urls, i = 0){
  if (i >= urls.length) return;
  const l = document.createElement("link");
  l.rel = "stylesheet"; l.href = urls[i]; l.onerror = () => { l.remove(); loadCss(urls, i + 1); };
  document.head.appendChild(l);
}

window.__report = {math: 0, mathErrors: [], figs: 0, figErrors: [], done: false};

async function main(){
  const report = document.getElementById("report");
  loadCss(CSS);
  try {
    await Promise.all([loadFirst(LIBS.marked), loadFirst(LIBS.katex), loadFirst(LIBS.mermaid)]);
  } catch (e) {
    report.className = "bad"; report.textContent = "渲染库没有加载成功（需要联网）：" + e.message;
    window.__report.done = true; window.__report.loadError = e.message; return;
  }
  const text = JSON.parse(document.getElementById("src").textContent);

  // 1. 先把公式换成占位符，避免 Markdown 解析器改动公式里的下划线和反斜杠；代码块和行内代码原样保留
  const maths = [];
  const guarded = text.replace(
    /(```[\s\S]*?```|`[^`\n]*`)|(\$\$[\s\S]+?\$\$)|(\$(?!\s)[^$\n]+?\$)/g,
    (m, code, block, inline) => {
      if (code) return code;
      maths.push({tex: block ? block.slice(2, -2) : inline.slice(1, -1), display: !!block});
      return "@@MATH" + (maths.length - 1) + "@@";
    });

  // 2. Markdown
  let html = marked.parse(guarded, {gfm: true});

  // 3. 公式
  html = html.replace(/@@MATH(\d+)@@/g, (m, i) => {
    const item = maths[+i];
    window.__report.math += 1;
    try {
      return katex.renderToString(item.tex, {displayMode: item.display, throwOnError: true, strict: "ignore"});
    } catch (e) {
      window.__report.mathErrors.push({index: +i, tex: item.tex.slice(0, 200), message: String(e.message).slice(0, 300)});
      return '<span class="err">[公式渲染失败] ' + item.tex.replace(/</g, "&lt;") + "</span>";
    }
  });
  document.getElementById("doc").innerHTML = html;

  // 4. mermaid 图：逐张渲染，记录失败的图
  mermaid.initialize({startOnLoad: false, theme: "neutral", securityLevel: "loose",
                      flowchart: {htmlLabels: true, useMaxWidth: true}});
  const blocks = [...document.querySelectorAll("pre > code.language-mermaid")];
  let n = 0;
  for (const code of blocks){
    n += 1; window.__report.figs += 1;
    const holder = document.createElement("div");
    holder.className = "fig"; holder.id = "fig-" + n;
    try {
      const out = await mermaid.render("mmd" + n, code.textContent);
      holder.innerHTML = out.svg;
    } catch (e) {
      window.__report.figErrors.push({index: n, message: String(e.message || e).slice(0, 400)});
      holder.innerHTML = '<div class="err">[第 ' + n + " 张图渲染失败] " + String(e.message || e).replace(/</g, "&lt;") + "</div>";
      document.querySelectorAll("#dmmd" + n + ", #mmd" + n).forEach(x => x.remove());
    }
    code.parentElement.replaceWith(holder);
  }
  const r = window.__report;
  const bad = r.mathErrors.length + r.figErrors.length;
  report.className = bad ? "bad" : "ok";
  report.textContent = "公式 " + r.math + " 处，失败 " + r.mathErrors.length + "；mermaid 图 " + r.figs + " 张，失败 " + r.figErrors.length + "。";
  r.done = true;
}
main();
</script>
</body></html>
"""


def build(md_path: pathlib.Path) -> pathlib.Path:
    text = md_path.read_text(encoding="utf-8")
    payload = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__TITLE__", md_path.stem).replace("__JSON__", payload)
    OUT.mkdir(exist_ok=True)
    out_path = OUT / (md_path.stem + ".html")
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    if len(sys.argv) > 1:
        # 相对路径先按当前目录找，找不到再按文档包的根目录找
        targets = []
        for arg in sys.argv[1:]:
            path = pathlib.Path(arg)
            if not path.exists() and not path.is_absolute():
                path = ROOT / arg
            targets.append(path.resolve())
    else:
        targets = sorted((ROOT / "docs").glob("*.md"))
        targets += [p for p in (ROOT / "README.md", ROOT / "AGENTS.md") if p.exists()]
    for md_path in targets:
        out_path = build(md_path)
        print(f"{md_path.relative_to(ROOT)} -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
