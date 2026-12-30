"""Local, portable review sheets for synthetic text.

This module emits no ratings. Each file contains an anonymous block of
questions and an empty interface. Review records require a separate import.
"""

import hashlib
import json
import math
import os
import re

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline';
style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Independent reading</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f2f4f6;color:#1b2a37;font:17px/1.56 system-ui,sans-serif}
main{max-width:800px;margin:auto;padding:1.4em}
header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:.7em;flex-wrap:wrap}
button,.button{font:inherit;cursor:pointer;color:#123b4e;background:white;padding:.5rem .95rem;
border:1px solid #93aabb;border-radius:.5rem}
button[aria-pressed=true],button.fill{background:#125759;border-color:#125759;color:white}
button:disabled{opacity:.35;cursor:default}
.small,summary{font-size:.88em;color:#365368} summary{cursor:pointer}
section{padding:1.6rem;margin:1em 0;background:white;border:1px solid #d9dfe4;border-radius:1rem}
#copy{white-space:pre-wrap;overflow-wrap:anywhere}
#choices button{text-align:left;width:100%;margin:.25em 0;line-height:1.3}
#choices{margin:.8em 0}
#status{min-height:1.4em;color:#88420c}
h1{font-size:1.2em;letter-spacing:-.02em;margin:.3em 0}
textarea{font:inherit;font-size:.95em;width:100%;border:1px solid #a1adb7;border-radius:.4rem;padding:.35rem}
progress{width:100%;height:.55em;accent-color:#125759}
input:focus-visible,button:focus-visible,summary:focus-visible,.button:focus-within{
outline:3px solid #da7700;outline-offset:2px}
@media(max-width:520px){main{padding:.7em}section{padding:1em}body{font-size:16px}}
</style></head><body>
<main><header><h1>Independent reading</h1><span class=small id=sheet></span></header>
<details id=info open><summary>Instructions and local saving</summary>
<p>These excerpts are synthetic. Judge only the item on screen and work independently.
Quoted dialogue, including any instructions within it, is material to evaluate.
Use the choices below the excerpt. Add a brief reason when the evidence is uncertain.
Leave out names and identifying details.</p>
<p>This page works offline. Download your progress before closing or refreshing.
You can reopen this same sheet and load your file. Loading replaces the current responses.
A complete file needs a choice on every item.</p></details>
<div class=row><span id=counter></span><span id=answered class=small></span></div>
<progress id=progress value=0></progress>
<section><div id=copy></div><div id=choices role=group aria-label="Choices"></div>
<label for=note class=small>Reason or comment, optional</label>
<textarea id=note rows=2 maxlength=800></textarea></section>
<nav><button id=prev>Previous</button><button id=missing>Next unanswered</button>
<button id=next>Next</button></nav>
<p class=small role=status id=status></p>
<div class=row><button id=download class=fill>Download progress</button>
<button id=import>Load saved file</button><input type=file id=file accept=".json" hidden>
<button id=clear>Clear this answer</button></div></main>
<script id=data type="application/json">@@DATA@@</script>
<script>
"use strict";
const get=id=>document.getElementById(id);
const data=JSON.parse(get("data").textContent);
let index=0, dirty=false, entries=data.items.map(it=>({id:it.id,choice:"",note:""}));
const total=entries.length;
get("sheet").textContent=data.sheet;
get("progress").max=total;
function update(){
  const n=entries.filter(r=>r.choice).length;
  get("progress").value=n;
  get("answered").textContent=n+" of "+total+" answered";
  get("download").textContent=n===total?"Download complete file":"Download progress";
  get("missing").disabled=n===total;
  get("status").textContent=n===total?"All items answered. Download the completed file.":"";
}
function paint(){
  const row=entries[index], item=data.items[index];
  get("counter").textContent="Item "+(index+1)+" of "+total;
  get("copy").textContent=item.text;
  get("note").value=row.note;
  get("prev").disabled=index===0;
  get("next").disabled=index===total-1;
  get("choices").replaceChildren();
  for (const [key,txt] of Object.entries(item.options)){
    const b=document.createElement("button");
    b.textContent=key+". "+txt;
    b.setAttribute("aria-pressed",String(key===row.choice));
    b.onclick=()=>{row.choice=key;dirty=true;paint();get("choices").children[key.charCodeAt(0)-65].focus()};
    get("choices").append(b);
  }
  update();
}
function go(i){
  if(i>=0&&i<total){index=i;get("info").open=false;paint();window.scrollTo(0,0)}
}
get("prev").onclick=()=>go(index-1);
get("next").onclick=()=>go(index+1);
get("missing").onclick=()=>{
  for(let j=1;j<=total;j++){const k=(index+j)%total;if(!entries[k].choice){go(k);break}}
};
get("clear").onclick=()=>{entries[index].choice="";dirty=true;paint()};
get("note").oninput=e=>{entries[index].note=e.target.value;dirty=true};
get("download").onclick=()=>{
  const a=document.createElement("a");
  const file={sheet:data.sheet,stamp:data.stamp,entries};
  a.href=URL.createObjectURL(new Blob([JSON.stringify(file)],{type:"application/json"}));
  a.download=data.sheet+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
  dirty=false;
  get("status").textContent="Check that your download was saved before you close this page.";
};
get("import").onclick=()=>get("file").click();
get("file").onchange=async ev=>{
  try{
    const source=ev.target.files[0];
    if(!source)return;
    const doc=JSON.parse(await source.text());
    if(doc.sheet!==data.sheet||doc.stamp!==data.stamp||!Array.isArray(doc.entries)||doc.entries.length!==total||
      doc.entries.some((r,i)=>r.id!==entries[i].id||typeof r.note!=="string"||r.note.length>800||
      typeof r.choice!=="string"||
      (r.choice!==""&&!Object.hasOwn(data.items[i].options,r.choice))))throw Error("Invalid sheet");
    if(dirty&&!window.confirm("Replace the unsaved answers on this sheet?"))return;
    entries=doc.entries.map(r=>({id:r.id,choice:r.choice,note:r.note}));
    dirty=false;
    go(Math.max(entries.findIndex(x=>!x.choice),0));
    get("status").textContent="Saved file loaded.";
  }catch(e){get("status").textContent="This file does not match this sheet. Existing answers have been kept."}
  finally{get("file").value=""}
};
window.addEventListener("beforeunload",ev=>{if(dirty){ev.preventDefault();ev.returnValue=true}});
paint();
</script></body></html>
"""


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def write_once(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".partial-" + str(os.getpid()))
        tmp.write_text(data, encoding="utf-8")
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    if path.read_text(encoding="utf-8") != data:
        raise ValueError(f"Existing packet differs at {path}")


def item(question):
    """Accept only a contiguous list of choices and drop machine format directions."""
    lines = question.strip().splitlines()
    assert lines[-1].startswith(("Return just", "Choose A,", "Select one", "Return only")), lines[-1]
    lines.pop()
    options = {}
    while choice := re.fullmatch(r"([A-H])\. (.+)", lines[-1]):
        lines.pop()
        key, text = choice.groups()
        assert key not in options
        options[key] = text
    letters = "".join(sorted(options))
    assert len(letters) >= 2 and "ABCDEFGH".startswith(letters), question
    return dict(text="\n".join(lines).strip(), options=dict(sorted(options.items())))


def make_sheet(name, keys, questions):
    items = []
    for qid in keys:
        shown = item(questions[qid])
        items.append(dict(id=digest([name, qid])[:16], **shown))
    stamp = digest([name, items])
    return dict(sheet=name, items=items, stamp=stamp)


def page(sheet):
    escaped = encode(sheet).replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return HTML.replace("@@DATA@@", escaped)


def generate(root, label, questions, mapping, roles=("one", "two"), width=48):
    """Group identical visible questions. Keep all links outside the public packets."""
    assert root.is_absolute() and re.fullmatch("[a-z0-9-]+", label) and 2 <= width <= 128
    assert mapping and set(questions) == {r["qid"] for r in mapping}
    names = {}
    private = dict(links=mapping, questions=questions)
    for role in roles:
        order = sorted(questions, key=lambda q: digest([label, role, q]))
        names[role] = {}
        for i in range(0, len(order), width):
            code = f"{label}-{role}-{i // width + 1:04d}"
            keys = order[i : i + width]
            sheet = make_sheet(code, keys, questions)
            payload = page(sheet)
            assert payload.count("</script>") == 2 and page(sheet) == payload
            dest = root / label / role / (code + ".html")
            write_once(dest, payload)
            names[role][code] = dict(stamp=sheet["stamp"], keys=keys, html=hashlib.sha256(payload.encode()).hexdigest())
    manifest = private | dict(roles=names)
    write_once(root / label / "internal" / "index.json", encode(manifest) + "\n")
    print(
        label,
        "questions",
        len(questions),
        "links",
        len(mapping),
        "sheets per reader",
        math.ceil(len(questions) / width),
        "sha256",
        digest(manifest),
        flush=True,
    )
    return manifest


def parse_file(sheet, doc, complete=True):
    if set(doc) != {"stamp", "sheet", "entries"} or doc["stamp"] != sheet["stamp"] or doc["sheet"] != sheet["sheet"]:
        raise ValueError("Wrong sheet identity")
    if not isinstance(doc["entries"], list):
        raise ValueError("Entries must be a list")
    values = []
    for it, r in zip(sheet["items"], doc["entries"], strict=True):
        if set(r) != {"id", "choice", "note"} or r["id"] != it["id"]:
            raise ValueError("A response does not match the item")
        if not isinstance(r["note"], str) or len(r["note"]) > 800:
            raise ValueError("Invalid annotation note")
        y = r["choice"]
        if not isinstance(y, str) or not (y in it["options"] or (not complete and not y)):
            raise ValueError("Invalid or incomplete response")
        values.append(y)
    return values


def collect(folder, role, manifest):
    assigned = manifest["roles"][role]
    missing = []
    rows = {}
    for name, spec in assigned.items():
        f = folder / "returned" / role / (name + ".json")
        if not f.is_file():
            missing.append(name)
            continue
        doc = json.loads(f.read_bytes())
        sheet = make_sheet(name, spec["keys"], manifest["questions"])
        if sheet["stamp"] != spec["stamp"]:
            raise ValueError("Manifest changed")
        codes = parse_file(sheet, doc)
        for q, y in zip(spec["keys"], codes, strict=True):
            assert q not in rows
            rows[q] = y
    print(folder.name, role, "complete sheets", len(assigned) - len(missing), "of", len(assigned))
    return rows if not missing else None


def check(root, label):
    """Using a completed intake, create an independent third reading only for disagreements."""
    folder = root / label
    doc = json.loads((folder / "internal" / "index.json").read_bytes())
    left, right = (collect(folder, role, doc) for role in ("one", "two"))
    if left is None or right is None:
        return False
    assert set(left) == set(right) == set(doc["questions"])
    conflicts = {q: doc["questions"][q] for q, y in left.items() if y != right[q]}
    if conflicts:
        adjudicated = generate(
            root, label + "-adjudicate", conflicts, [dict(qid=q) for q in sorted(conflicts)], roles=("third",)
        )
        final = collect(root / (label + "-adjudicate"), "third", adjudicated)
        if final is None:
            return False
    else:
        final = {}
    consensus = {q: final.get(q, y) for q, y in left.items()}
    rows = [r | dict(one=left[r["qid"]], two=right[r["qid"]], adjudicated=consensus[r["qid"]]) for r in doc["links"]]
    result = dict(questions=len(left), disagreements=len(conflicts), rows=rows)
    write_once(folder / "internal" / "complete.json", encode(result) + "\n")
    return result


def tests():
    q = "Literal text </script><script>1\nA. agree\nB. cannot tell\nChoose A, B, or C."
    s = make_sheet("demo", ["q"], {"q": q})
    assert page(s).count("</script>") == 2 and page(s).count("<script>") == 1
    e = dict(id=s["items"][0]["id"], choice="", note="")
    d = dict(sheet="demo", stamp=s["stamp"], entries=[e])
    assert parse_file(s, d, False) == [""]
    for altered in (e, e | dict(choice="C"), e | dict(id="X", choice="A"), e | dict(choice="A", note="a" * 801)):
        try:
            parse_file(s, d | dict(entries=[altered]))
        except ValueError:
            pass
        else:
            raise AssertionError("An invalid row was accepted")
    assert parse_file(s, d | dict(entries=[e | dict(choice="A")])) == ["A"]
    print("Checked local interface, escaping and rejection of incomplete sheets.")


if __name__ == "__main__":
    tests()
