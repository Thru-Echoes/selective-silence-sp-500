# ruff: noqa: E501  (the embedded HTML template has long lines)
"""The author-reference labelling sheet for step PL: a local, self-contained HTML page.

Oliver labels the 60 author-reference passages with version 0 of our label
sets and writes review notes as he goes. The page shows passages under
neutral ids only (no source, date, company or speaker), offers every value of
every set with its definition on hover, saves progress in the browser, and
exports the labels and notes as CSV files. It is written outside the
repository, since it holds passage text, and is never published.

Exports: ``SHEET_COLUMNS``, ``get_author_sheet_html``.
"""

from __future__ import annotations

import html
import json

from call_pilot.labels import Codebook

SHEET_COLUMNS = (
    "neutral_id",
    "relevance",
    "topic_main",
    "topic_second",
    "climate_action",
    "fossil_supply",
    "political_conflict",
    "policy_exposure",
    "note",
)


def get_author_sheet_html(book: Codebook, passages: list[dict[str, str]], sheet_id: str) -> str:
    """The labelling page for ``passages`` (dicts with neutral_id and text). Pure.

    Inputs: the frozen codebook, the passages in display order, and an id that
    keys the browser's saved progress. Output: one HTML document with no
    external resources.
    """
    sets = [
        {
            "set_id": s.set_id,
            "name": s.name,
            "question": s.question,
            "values": [
                {
                    "id": v.value_id,
                    "name": v.name,
                    "tip": f"{v.definition} Include: {v.include} Exclude: {v.exclude}",
                }
                for v in s.values
            ],
        }
        for s in book.sets
    ]
    data = {
        "sheet_id": sheet_id,
        "codebook_id": book.codebook_id,
        "rules": book.general_rules,
        "sets": sets,
        "passages": passages,
        "columns": list(SHEET_COLUMNS),
    }
    payload = (
        json.dumps(data, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    return _TEMPLATE.replace("__DATA__", payload).replace("__TITLE__", html.escape(sheet_id))


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Author reference labels</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--line:#dedbd2;--card:#fff;--accent:#2f5d50;--sel:#e3eee9;--warn:#9a4b1c}
@media (prefers-color-scheme: dark){:root{--bg:#171716;--fg:#ecebe6;--muted:#a3a19a;--line:#33322f;--card:#201f1d;--accent:#8cc2b0;--sel:#26352f;--warn:#e0a273}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
header h1{font-size:16px;margin:0 12px 0 0}button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:5px 10px;cursor:pointer}
button.primary{background:var(--accent);color:var(--bg);border-color:var(--accent)}#progress{color:var(--muted)}
main{max-width:980px;margin:0 auto;padding:16px}details.rules{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:0 0 18px}
.card.done{border-color:var(--accent)}.pid{font:12px ui-monospace,Menlo,monospace;color:var(--muted)}
.text{white-space:pre-wrap;margin:8px 0 12px;font-size:15.5px}.set{margin:8px 0}.q{font-size:13px;color:var(--muted);margin-bottom:4px}
.opts{display:flex;flex-wrap:wrap;gap:6px}.opt{border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px;cursor:pointer;user-select:none}
.opt.on{background:var(--sel);border-color:var(--accent);font-weight:600}.opt.dim{opacity:.45}
textarea{width:100%;min-height:44px;font:inherit;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);padding:6px}
.warn{color:var(--warn);font-size:13px}#review{min-height:140px}
</style></head><body>
<header><h1>Author reference labels</h1><span id="progress"></span>
<button class="primary" id="dl">Download labels CSV</button><button id="dln">Download review notes</button>
<span class="pid">__TITLE__</span></header>
<main>
<details class="rules" open><summary><b>How to label</b> (hover any value for its definition)</summary><ul id="rules"></ul>
<p>Topic applies only when relevance is climate, energy or both. Progress saves in this browser as you go; when done, download the labels CSV and the review notes and save both in this folder as <code>author_reference_labels.csv</code> and <code>author_reference_review_notes.txt</code>.</p></details>
<div id="cards"></div>
<div class="card"><b>Review notes for version 1 of the label sets</b><div class="q">Anything to keep, rename, merge, split, drop or add, and any rule that was hard to apply.</div><textarea id="review"></textarea></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const KEY='author-ref:'+D.sheet_id;let S={};try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){S={}}
S.labels=S.labels||{};S.review=S.review||'';
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}prog()}
const rules=document.getElementById('rules');D.rules.forEach(r=>{const li=document.createElement('li');li.textContent=r;rules.appendChild(li)});
const setMap={};D.sets.forEach(s=>setMap[s.set_id]=s);
const fields=[['relevance','relevance'],['topic_main','topic'],['topic_second','topic'],['climate_action','climate_action'],['fossil_supply','fossil_supply'],['political_conflict','political_conflict'],['policy_exposure','policy_exposure']];
function required(L){const rel=L.relevance;const need=['relevance','climate_action','fossil_supply','political_conflict','policy_exposure'];if(['climate','energy','both'].includes(rel))need.push('topic_main');return need}
function complete(id){const L=S.labels[id]||{};return required(L).every(f=>L[f])}
const cards=document.getElementById('cards');
D.passages.forEach((p,i)=>{const c=document.createElement('div');c.className='card';c.id='c-'+p.neutral_id;
 c.innerHTML=`<div class="pid">${i+1} of ${D.passages.length} · ${p.neutral_id}</div>`;const t=document.createElement('div');t.className='text';t.textContent=p.text;c.appendChild(t);
 S.labels[p.neutral_id]=S.labels[p.neutral_id]||{};const L=S.labels[p.neutral_id];
 fields.forEach(([f,sid])=>{const s=setMap[sid];const box=document.createElement('div');box.className='set';
  const q=document.createElement('div');q.className='q';q.textContent=(f==='topic_second'?'Topic, optional second value':f==='topic_main'?'Topic, main value: '+s.question:s.name+': '+s.question);box.appendChild(q);
  const o=document.createElement('div');o.className='opts';
  s.values.forEach(v=>{const b=document.createElement('span');b.className='opt';b.textContent=(sid==='topic'&&v.id.startsWith('T')?v.id+' ':'')+v.name;b.title=v.tip;b.dataset.v=v.id;
   b.onclick=()=>{L[f]=(L[f]===v.id)?'':v.id;render(c,p.neutral_id);save()};o.appendChild(b)});
  box.appendChild(o);box.dataset.f=f;c.appendChild(box)});
 const n=document.createElement('textarea');n.placeholder='Note on this passage (optional)';n.value=L.note||'';n.oninput=()=>{L.note=n.value;save()};c.appendChild(n);
 const w=document.createElement('div');w.className='warn';c.appendChild(w);cards.appendChild(c);render(c,p.neutral_id)});
function render(c,id){const L=S.labels[id];const topicOn=['climate','energy','both'].includes(L.relevance);
 c.querySelectorAll('.set').forEach(box=>{const f=box.dataset.f;box.querySelectorAll('.opt').forEach(b=>{b.classList.toggle('on',L[f]===b.dataset.v);b.classList.toggle('dim',(f.startsWith('topic'))&&!topicOn)})});
 if(!topicOn){if(L.topic_main||L.topic_second){L.topic_main='';L.topic_second=''}}
 if(L.topic_second&&L.topic_second===L.topic_main){L.topic_second=''}
 c.classList.toggle('done',complete(id));c.querySelector('.warn').textContent=complete(id)?'':'Not finished';}
const rv=document.getElementById('review');rv.value=S.review;rv.oninput=()=>{S.review=rv.value;save()};
function prog(){const n=D.passages.filter(p=>complete(p.neutral_id)).length;document.getElementById('progress').textContent=`${n} of ${D.passages.length} done`}
function csvCell(x){x=(x||'').toString();return /[",\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x}
function download(name,text){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));a.download=name;a.click()}
document.getElementById('dl').onclick=()=>{const rows=[D.columns.join(',')];D.passages.forEach(p=>{const L=S.labels[p.neutral_id]||{};rows.push(D.columns.map(c=>csvCell(c==='neutral_id'?p.neutral_id:L[c])).join(','))});download('author_reference_labels.csv',rows.join('\n')+'\n')};
document.getElementById('dln').onclick=()=>download('author_reference_review_notes.txt',S.review||'');
prog();
</script></body></html>
"""
