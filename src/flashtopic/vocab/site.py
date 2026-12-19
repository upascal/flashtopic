"""A self-contained page for keyword tables: one view per question, one tab per table, items as
rows, groups (e.g. models) as columns, a heat cell per pair, the regex behind each item on demand.

:func:`question_data` turns one run folder (``plan.yaml``, ``vocab.yaml``, ``kw_tables.csv`` from
:func:`flashtopic.vocab.pipeline.run_plan`) and its answers into the page's data; :func:`build`
writes ``index.html`` + ``data.json``. All wording (title, intro, notes) and the group families
come from the caller.

Tables whose names share the text before ``", "`` (``"Death toll, A"``, ``"Death toll, B"``) are
shown as one tab with row groups.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Sequence

import pandas as pd

from flashtopic.vocab.plan import AGREEMENT_TABLE, Plan, load_plan
from flashtopic.vocab.vocabulary import load_vocabulary

PALETTE = [("#3d6f9e", "#7fa9d6"), ("#c0533f", "#e58b78"), ("#3f8a4f", "#7cc28b"), ("#7d5aa3", "#b59ad8"),
           ("#a0722a", "#d6a75e"), ("#2f8a88", "#6cc4c1")]


def question_data(run_dir: str | Path, slug: str, answers: pd.DataFrame, *, group_col: str = "model",
                  text_col: str = "text", prompt: str | None = None) -> dict:
    """The page's data for one question: its tables (rows: items with overall share, share per
    group, the regex and its note) from ``run_dir``, and median words per answer per group from
    ``answers`` (the answers counted in the tables)."""
    d = Path(run_dir)
    k = pd.read_csv(d / "kw_tables.csv")
    plan = load_plan(d / "plan.yaml") if (d / "plan.yaml").exists() else Plan(prompts=[], axes=[])
    voc = load_vocabulary(d / "vocab.yaml")
    groups = [g for g in dict.fromkeys(k.group) if g != "All"]
    words = answers.assign(_w=answers[text_col].str.split().str.len()).groupby(group_col)["_w"].median()
    per = answers.groupby(group_col).size()
    ax = {a.name: a for a in plan.axes}
    tables = []
    for tb in [a.name for a in plan.axes if a.name in set(k.table)] + [t for t in dict.fromkeys(k.table) if t not in ax]:
        t = k[k.table == tb]
        a = ax.get(tb)
        rows = []
        for lab_name in t[t.group == "All"].sort_values("share", ascending=False).label:
            s = t[t.label == lab_name].set_index("group").share
            lab = voc.tables[tb].labels.get(lab_name)
            rows.append({"l": lab_name, "a": round(float(s["All"]) * 1000),
                         "s": [round(float(s.get(m, 0)) * 100) for m in groups],
                         "p": 1 if (lab and lab.findable == "partial") else 0,
                         "r": lab.regex if lab else "", "n": (lab.note if lab else "")[:400]})
        tid = re.sub(r"[^a-z0-9]+", "-", tb.lower()).strip("-")[:40].strip("-")
        tables.append({"id": tid, "name": tb, "kind": a.kind if a else "agreement" if tb == AGREEMENT_TABLE else "", "method": a.method if a else "regex",
                       "varies": a.varies if a else "Items that nearly every answer mentions, for reference."
                       if tb == AGREEMENT_TABLE else "", "rows": rows})
    return {"slug": slug, "prompt": prompt or str(answers["prompt"].iloc[0]), "n": int(len(answers)), "models": groups,
            "words": [int(words[m]) for m in groups], "per": [int(per.get(m, 0)) for m in groups], "tables": tables,
            "judge": [{"name": a.name, "varies": a.varies} for a in plan.axes if a.method == "judge"],
            "notes": plan.notes}


def render(*, title: str, intro: str = "", sections: Sequence[tuple[str, str]] = (),
           families: Sequence[tuple[str, str]] = (), n_questions: int = 4, group: str = "model",
           groups: str = "models", pages: Sequence[tuple[str, str]] = (), pages_label: str = "Columns") -> str:
    """The page's HTML. ``sections``: ``[(heading, html body)]`` notes under the table (bodies are
    inserted as given: pass escaped text or trusted markup). ``families``: ``[(name prefix,
    label)]``; columns whose name starts with a prefix get that family's colour. ``pages``:
    ``[(label, href)]`` sibling pages of the same tables (e.g. by model, by question), shown as a
    ``pages_label`` dropdown beside the row order; the entry with an empty href is this page.
    Choosing another opens it with the same table and question (the address's #part)."""
    light = " ".join(f"--f{i}:{PALETTE[i % len(PALETTE)][0]};" for i in range(len(families)))
    dark = " ".join(f"--f{i}:{PALETTE[i % len(PALETTE)][1]};" for i in range(len(families)))
    legend = "".join(f'<span style="--c:var(--f{i})">{html.escape(lab)}</span>' for i, (_, lab) in enumerate(families))
    fams = json.dumps([[p, f"f{i}"] for i, (p, _) in enumerate(families)], ensure_ascii=False).replace("</", "<\\/")
    secs = "\n".join(f"    <section>\n      <h3>{html.escape(h)}</h3>\n      {b}\n    </section>" for h, b in sections)
    pager = ""
    if pages:
        opts = "".join(f'<option value="{html.escape(href)}"{" selected" if not href else ""}>{html.escape(lab)}</option>'
                       for lab, href in pages)
        pager = (f'<label class="ctrl" for="pages">{html.escape(pages_label)}\n'
                 f'      <select id="pages">{opts}</select>\n    </label>\n    ')
    out = TEMPLATE
    for k, v in {"{{TITLE}}": html.escape(title), "{{INTRO}}": html.escape(intro), "{{FAM_LIGHT}}": light,
                 "{{FAM_DARK}}": dark, "{{FAM_LEGEND}}": legend, "{{FAMS_JS}}": fams, "{{SECTIONS}}": secs,
                 "{{QCOLS}}": str(max(1, min(n_questions, 4))), "{{GROUPS}}": html.escape(groups),
                 "{{GROUP}}": html.escape(group), "{{PAGES}}": pager}.items():
        out = out.replace(k, v)
    return out


def build(questions: Sequence[dict], out_dir: str | Path, **page) -> Path:
    """Write ``index.html`` (see :func:`render` for ``page``) and ``data.json`` (``questions``
    from :func:`question_data`) to ``out_dir``. Returns the page's path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js = json.dumps(list(questions), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (out / "data.json").write_text(js, encoding="utf-8")
    page.setdefault("n_questions", len(questions))
    (out / "index.html").write_text(render(**page), encoding="utf-8")
    return out / "index.html"


TEMPLATE = r"""<!DOCTYPE html>
<title>{{TITLE}}</title>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@400;500&family=IBM+Plex+Mono:wght@400&display=swap">
<style>
/* Layout: one question per view; tabs pick a table; items as rows, groups as columns, a heat cell per pair. */
:root{
  --bg:#f7f8f9; --panel:#ffffff; --ink:#1b2128; --muted:#5d6874; --line:#dde2e7;
  --heat:#1d4e72; --accent:#1d4e72; --chip:#eaf0f5; --warn:#c0533f;
  {{FAM_LIGHT}}
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --cond:"IBM Plex Sans Condensed","IBM Plex Sans",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#12161b; --panel:#181d23; --ink:#e4e8ec; --muted:#9aa5b0; --line:#2b333c;
  --heat:#7fb4dc; --accent:#8cbde2; --chip:#1f2a35; --warn:#e58b78;
  {{FAM_DARK}} color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#12161b; --panel:#181d23; --ink:#e4e8ec; --muted:#9aa5b0; --line:#2b333c;
  --heat:#7fb4dc; --accent:#8cbde2; --chip:#1f2a35; --warn:#e58b78;
  {{FAM_DARK}} color-scheme:dark}
body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.5}
.wrap{max-width:1280px;margin:0 auto;padding-block:20px 48px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:18px}
header h1{font-size:22px;font-weight:600;margin:0;text-wrap:balance;letter-spacing:-.01em}
header p{margin:4px 0 0;color:var(--muted);max-width:70ch}
nav.q{display:grid;grid-template-columns:repeat({{QCOLS}},minmax(0,1fr));gap:8px}
@media (max-width:760px){nav.q{grid-template-columns:repeat(2,minmax(0,1fr))}}
nav.q a{display:flex;flex-direction:column;gap:2px;padding:10px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);text-decoration:none}
nav.q a small{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
nav.q a span{font-weight:500}
nav.q a[aria-current="true"]{border-color:var(--accent);box-shadow:inset 0 -3px 0 var(--accent)}
nav.q a:focus-visible,nav.t button:focus-visible,select:focus-visible,th button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
nav.t{display:flex;flex-wrap:wrap;gap:6px}
nav.t button{font:inherit;font-size:13px;padding:5px 10px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
nav.t button[aria-selected="true"]{background:var(--accent);border-color:var(--accent);color:var(--panel)}
.head{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:flex-end;justify-content:space-between}
.head h2{margin:0;font-size:18px;font-weight:600;text-wrap:balance}
.head p{margin:4px 0 0;color:var(--muted);max-width:80ch}
.badges{display:flex;gap:6px;margin-top:6px;flex-wrap:wrap}
.badge{font-size:11px;letter-spacing:.04em;text-transform:uppercase;padding:2px 7px;border-radius:4px;background:var(--chip);color:var(--muted)}
.badge.warn{color:var(--warn)}
.ctrl{display:flex;gap:8px;align-items:center;color:var(--muted);font-size:13px}
select{font:inherit;font-size:13px;padding:4px 6px;border:1px solid var(--line);border-radius:4px;background:var(--panel);color:var(--ink)}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--panel)}
table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums}
th,td{padding:0}
thead th{position:sticky;top:0;background:var(--panel);z-index:2;vertical-align:bottom;border-bottom:1px solid var(--line)}
th.corner{position:sticky;left:0;z-index:3;text-align:left;padding:8px 10px;font-weight:500;color:var(--muted);font-size:12px;min-width:200px}
th.m{min-width:34px;width:34px;height:150px}
th.m button{all:unset;cursor:pointer;display:block;writing-mode:vertical-rl;transform:rotate(180deg);font-family:var(--cond);font-size:12px;padding:6px 0 6px;margin:0 auto;white-space:nowrap;color:var(--ink)}
th.m button[aria-pressed="true"]{text-decoration:underline;text-underline-offset:3px;font-weight:500}
th.m i{display:block;height:3px;margin:0 3px}
th.all{min-width:46px;width:46px}
th.all button{font-weight:600}
td.l{position:sticky;left:0;background:var(--panel);z-index:1;padding:3px 10px 3px 10px;white-space:nowrap;max-width:300px;overflow:hidden;text-overflow:ellipsis;border-right:1px solid var(--line)}
td.l em{font-style:normal;color:var(--muted);font-size:11px;margin-left:4px}
td.c{min-width:34px;width:34px;height:24px;text-align:center;font-size:10.5px;letter-spacing:-.03em;border:1px solid var(--panel);font-family:var(--mono);cursor:default}
td.c.all{min-width:46px;width:46px;font-weight:600;border-right:6px solid var(--panel)}
tr.len td{font-size:10.5px;color:var(--muted);height:22px;font-family:var(--mono);border-bottom:1px solid var(--line)}
tr.len td.l{font-family:var(--sans);font-size:12px}
tr.grp td{font-weight:600;padding:10px 10px 4px;font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);background:var(--panel);position:sticky;left:0}
tbody tr:not(.len):not(.grp):hover td.l{color:var(--accent)}
.ctrls{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
.ctrl input{accent-color:var(--accent);margin:0 2px 0 0}
tr.pat td{padding:0 0 8px;border-bottom:1px solid var(--line)}
tr.pat div{position:sticky;left:0;max-width:min(980px,calc(100vw - 48px));padding:2px 10px 0;display:flex;flex-direction:column;gap:2px}
tr.pat code{font-family:var(--mono);font-size:11.5px;color:var(--accent);word-break:break-all;white-space:pre-wrap}
tr.pat span{font-size:11.5px;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;color:var(--muted);font-size:12px}
.ramp{display:flex;align-items:center;gap:6px}
.ramp b{display:inline-block;width:120px;height:10px;border-radius:2px;background:linear-gradient(90deg,var(--panel),var(--heat));border:1px solid var(--line)}
.fam{display:flex;gap:12px;flex-wrap:wrap}
.fam span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px;background:var(--c)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12px;padding:6px 8px;border-radius:4px;max-width:280px;z-index:20}
.notes{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.notes section{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 14px;min-width:0}
.notes h3{margin:0 0 6px;font-size:13px;font-weight:600}
.notes p,.notes li{margin:0 0 6px;color:var(--muted);font-size:13px;max-width:70ch}
.notes ul{margin:0;padding-left:18px}
.prompt{font-size:15px;margin:0}
.prompt q{font-weight:600}
@media (max-width:600px){th.corner{min-width:130px}td.l{max-width:160px}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>

<div class="wrap">
  <header>
    <h1>{{TITLE}}</h1>
    <p>{{INTRO}}</p>
  </header>
  <nav class="q" id="qnav" aria-label="Question"></nav>
  <nav class="t" id="tnav" role="tablist" aria-label="Table"></nav>
  <div class="head">
    <div>
      <h2 id="tname"></h2>
      <p id="tvaries"></p>
      <div class="badges" id="tbadges"></div>
    </div>
    <div class="ctrls">
    {{PAGES}}<label class="ctrl" for="pat"><input type="checkbox" id="pat"> Show patterns</label>
    <label class="ctrl" for="order">Order rows
      <select id="order">
        <option value="all">by share, all {{GROUPS}}</option>
        <option value="spread">by spread across {{GROUPS}}</option>
        <option value="az">A to Z</option>
      </select>
    </label>
    </div>
  </div>
  <div class="scroll" id="grid"></div>
  <div class="legend">
    <span class="ramp">0% <b></b> 100% of a {{GROUP}}'s answers</span>
    <span class="fam">{{FAM_LEGEND}}</span>
    <span>Click a {{GROUP}}'s name to order rows by it.</span>
  </div>
  <div class="notes">
{{SECTIONS}}
    <section id="qnotes" hidden>
      <h3>Notes for this question</h3>
      <div id="qnotesbody"></div>
    </section>
  </div>
</div>
<div id="tip" hidden></div>

<script>
let DATA = [];
const FAMS = {{FAMS_JS}};  // [[name prefix, css var], ...]
const fam = m => { const f = FAMS.find(([p]) => m.startsWith(p)); return f ? f[1] : ""; };
const clean = s => s.replace(/-+$/,"");
const $ = id => document.getElementById(id);
let state = {q: null, t: null, order: "all", by: null, pat: false};

// tabs: tables sharing the text before ", " (e.g. "Death toll, ...") become one tab with row groups
function tabsOf(q){
  const tabs=[];
  for(const t of q.tables){
    const m=t.name.match(/^(.+?), (.+)$/);
    const last=tabs[tabs.length-1];
    if(m && last && last.prefix===m[1]){ last.parts.push({head:m[2],t}); continue; }
    tabs.push({id:clean(m?m[1].toLowerCase().replace(/[^a-z0-9]+/g,"-"):t.id), name:m?m[1]:t.name, prefix:m?m[1]:null, parts:[{head:m?m[2]:null,t}]});
  }
  for(const tab of tabs) if(tab.parts.length===1){ tab.name=tab.parts[0].t.name; tab.id=clean(tab.parts[0].t.id); tab.parts[0].head=null; }
  return tabs;
}

function readHash(){
  const h=decodeURIComponent(location.hash.slice(1));
  const q=DATA.find(d=>h===d.slug||h.startsWith(d.slug+"-"));
  if(q){ state.q=q.slug; state.t=h.length>q.slug.length?h.slice(q.slug.length+1):null; }
  state.by=null;
}

function heat(v){ return `color-mix(in oklab, var(--heat) ${Math.round(v)}%, var(--panel))`; }

function render(){
  const q=DATA.find(d=>d.slug===state.q);
  const tabs=tabsOf(q);
  const tab=tabs.find(t=>t.id===state.t)||tabs[0];
  state.t=tab.id;

  $("qnav").replaceChildren(...DATA.map(d=>{
    const a=document.createElement("a"); a.href="#"+d.slug; a.setAttribute("aria-current", d.slug===q.slug);
    const s=document.createElement("small"); s.textContent=d.tables.length+" tables · "+d.n.toLocaleString()+" answers";
    const t=document.createElement("span"); t.textContent=d.prompt;
    a.append(t,s); return a;
  }));

  $("tnav").replaceChildren(...tabs.map(t=>{
    const b=document.createElement("button"); b.role="tab"; b.textContent=t.name; b.setAttribute("aria-selected", t===tab);
    b.onclick=()=>{ location.hash=q.slug+"-"+t.id; }; return b;
  }));

  const first=tab.parts[0].t;
  $("tname").textContent=tab.name;
  $("tvaries").textContent=tab.parts.map(p=>p.t.varies).filter((v,i,a)=>a.indexOf(v)===i).join(" ");
  const b=[];
  const kinds={names:"names",figures:"figures",terms:"terms",framing:"framing",claims:"claims",agreement:"near-universal items"};
  b.push(kinds[first.kind]||first.kind);
  if(tab.parts.some(p=>p.t.method==="partial")) b.push("partial: lower bounds");
  $("tbadges").replaceChildren(...b.map(x=>{const s=document.createElement("span"); s.className="badge"+(x.startsWith("partial")?" warn":""); s.textContent=x; return s;}));

  // notes
  const notes=[...(q.judge||[]).map(j=>"Needs a judge, not keywords: "+j.name+". "+j.varies)];
  if(q.notes) notes.push(q.notes);
  $("qnotes").hidden=!notes.length;
  $("qnotesbody").replaceChildren(...notes.map(n=>{const p=document.createElement("p"); p.textContent=n; return p;}));

  // table
  const M=q.models;
  const tbl=document.createElement("table");
  const thead=tbl.createTHead(); const hr=thead.insertRow();
  const c0=document.createElement("th"); c0.className="corner"; c0.textContent=state.by?("Ordered by "+state.by):"Item"; hr.append(c0);
  const mkHead=(name,cls,col)=>{
    const th=document.createElement("th"); th.className=cls;
    const bt=document.createElement("button"); bt.textContent=name; bt.setAttribute("aria-pressed", state.by===name);
    bt.title="Order rows by "+name;
    bt.onclick=()=>{ state.by = state.by===name ? null : name; render(); };
    th.append(bt);
    const i=document.createElement("i"); i.style.background= col?`var(--${col})`:"transparent"; th.append(i);
    return th;
  };
  hr.append(mkHead("All {{GROUPS}}","m all",null));
  M.forEach(m=>hr.append(mkHead(m,"m",fam(m))));
  const tb=tbl.createTBody();
  const lr=tb.insertRow(); lr.className="len";
  const l0=lr.insertCell(); l0.className="l"; l0.textContent="Median words per answer";
  const la=lr.insertCell(); la.className="c all"; la.textContent="";
  q.words.forEach((w,j)=>{const c=lr.insertCell(); c.className="c"; c.textContent=w; c.dataset.tip=`${M[j]}: median ${w} words per answer`;});

  const sortRows=rows=>{
    const r=[...rows];
    if(state.by && state.by!=="All {{GROUPS}}"){ const j=M.indexOf(state.by); r.sort((a,b)=>b.s[j]-a.s[j]||b.a-a.a); }
    else if(state.order==="spread") r.sort((a,b)=>(Math.max(...b.s)-Math.min(...b.s))-(Math.max(...a.s)-Math.min(...a.s)));
    else if(state.order==="az") r.sort((a,b)=>a.l.localeCompare(b.l));
    else r.sort((a,b)=>b.a-a.a);
    return r;
  };
  for(const part of tab.parts){
    if(part.head){ const g=tb.insertRow(); g.className="grp"; const c=g.insertCell(); c.colSpan=M.length+2; c.textContent=part.head; }
    for(const r of sortRows(part.t.rows)){
      const tr=tb.insertRow();
      const l=tr.insertCell(); l.className="l"; l.textContent=r.l; l.title=r.l;
      if(r.p){ const e=document.createElement("em"); e.textContent="partial"; l.append(e); }
      const all=r.a/10;
      const ca=tr.insertCell(); ca.className="c all"; ca.textContent=Math.round(all);
      ca.style.background=heat(all); ca.style.color= all>55?"var(--panel)":"var(--ink)";
      ca.dataset.tip=`${r.l} · all {{GROUPS}}: ${all.toFixed(1)}% of ${q.n.toLocaleString()} answers`;
      r.s.forEach((v,j)=>{
        const c=tr.insertCell(); c.className="c"; c.textContent=v;
        c.style.background=heat(v); c.style.color= v>55?"var(--panel)":"var(--ink)";
        c.dataset.tip=`${r.l} · ${M[j]}: ${v}% of ${q.per[j]} answers`;
      });
      if(state.pat && r.r){
        const pr=tb.insertRow(); pr.className="pat";
        const pc=pr.insertCell(); pc.colSpan=M.length+2;
        const box=document.createElement("div");
        const code=document.createElement("code"); code.textContent=r.r;
        box.append(code);
        if(r.n){ const n=document.createElement("span"); n.textContent=r.n; box.append(n); }
        pc.append(box);
      }
    }
  }
  $("grid").replaceChildren(tbl);
  $("order").value=state.order;
  $("order").disabled=!!state.by && state.by!=="All {{GROUPS}}";
}

// tooltip
const tip=$("tip");
document.addEventListener("pointerover",e=>{const t=e.target.closest("[data-tip]"); if(!t){tip.hidden=true;return;} tip.textContent=t.dataset.tip; tip.hidden=false;});
document.addEventListener("pointermove",e=>{ if(tip.hidden) return; const x=Math.min(e.clientX+12, innerWidth-tip.offsetWidth-8); const y=e.clientY+16+tip.offsetHeight>innerHeight? e.clientY-tip.offsetHeight-10 : e.clientY+16; tip.style.left=x+"px"; tip.style.top=y+"px"; });
document.addEventListener("pointerleave",()=>tip.hidden=true);
$("pat").onchange=e=>{ state.pat=e.target.checked; render(); };
$("order").onchange=e=>{ state.order=e.target.value; state.by=null; render(); };
if($("pages")) $("pages").onchange=e=>{ if(e.target.value) location.href=e.target.value+location.hash; };
addEventListener("hashchange",()=>{ readHash(); render(); });
fetch("data.json").then(r=>{ if(!r.ok) throw new Error(r.status); return r.json(); })
  .then(d=>{ DATA=d; state.q=DATA[0].slug; readHash(); render(); })
  .catch(()=>{ $("grid").textContent="The table data did not load. Reload the page to try again."; });
</script>
"""
