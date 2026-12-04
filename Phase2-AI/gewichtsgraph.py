"""Exportiert den lokalen ViT-Klassifikationskopf und alle Encoder-Gewichte als Offline-Graph.
Aufruf: python gewichtsgraph.py (neben best_model/ und Data/).
Abhängigkeiten: numpy, Pillow.
"""
import base64
import csv
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BLUE = np.array([43, 107, 190])
ORANGE = np.array([219, 108, 27])
PAPER = np.array([253, 252, 248])


def read_checkpoint(path):
    raw = path.read_bytes()
    size = struct.unpack_from("<Q", raw)[0]
    meta = json.loads(raw[8:8 + size])
    arrays = {}
    for key, spec in meta.items():
        if key == "__metadata__":
            continue
        if spec["dtype"] != "F32":
            raise ValueError(f"Unerwarteter Datentyp in {key}: {spec['dtype']}")
        offset = 8 + size + spec["data_offsets"][0]
        shape = spec["shape"]
        arrays[key] = np.frombuffer(raw, "<f4", int(np.prod(shape)), offset=offset).reshape(shape)
    return arrays, hashlib.sha256(raw).hexdigest()


def stroke_preview(draw, values, start, end, diagonal, global_max):

    # Jede gelernte Kante wird gezeichnet. Große Beträge liegen im Vordergrund.
    cols = values.size if diagonal else values.shape[1]
    rows = values.size if diagonal else values.shape[0]
    x0, lo0, hi0 = start
    x1, lo1, hi1 = end
    sy = np.rint(np.linspace(lo0, hi0, cols)).astype(int)
    ty = np.rint(np.linspace(lo1, hi1, rows)).astype(int)
    flat = values.ravel()
    
    # Gleiche lineare Breitenskala innerhalb einer Matrix. Die Übersicht
    # rastert auf 256 Zeichenstile, die Detailansicht nutzt die Float-Werte.

    levels = np.rint(255 * np.abs(flat) / global_max).clip(0, 255).astype(np.int32)
    palette = {}
    for sign, color in [(False, BLUE), (True, ORANGE)]:
        for index in range(256):
            strength = index / 255
            opacity = 0.10 + 0.90 * strength ** 0.72
            rgb = tuple(np.rint(PAPER * (1-opacity) + color * opacity).astype(int))
            palette[(sign, index)] = (rgb, max(1, round(0.7 + 4.5 * strength)))

    # Bei der Miniatur fallen viele Kanten auf dieselben Pixel. Für identische
    # Endpunkte behält die stärkste Kante die sichtbare obere Zeichenebene.
    for index in np.argsort(levels, kind="stable"):
        row, col = (index, index) if diagonal else divmod(index, cols)
        rgb, width = palette[(flat[index] >= 0, levels[index])]
        draw.line((x0, int(sy[col]), x1, int(ty[row])), fill=rgb, width=width)


def preview(matrices, kind):
    image = Image.new("RGB", (410, 136), tuple(PAPER))
    draw = ImageDraw.Draw(image)
    def pos(x, low=24, high=110):
        return (x, low, high)
    if kind == "block":
        # Das Zusammenführen der Attention-Köpfe hat keine feste Gewichtsmatrix.
        pairs = [(pos(8), pos(30)),
                 (pos(30), pos(103, 5, 39)), (pos(30), pos(103, 49, 83)),
                 (pos(30), pos(103, 93, 127)), (pos(145), pos(201)),
                 (pos(213), pos(236)), (pos(236), pos(313, 5, 128)),
                 (pos(313, 5, 128), pos(401))]
        for y in (22,66,110):
            draw.line((103,y,132,67,145,67),fill=(160,164,162),width=2)
        draw.line((201,67,213,67),fill=(160,164,162),width=2)
    elif kind == "input":
        pairs = [(pos(15,4,130),pos(391,29,106))]
    else:
        pairs = [(pos(12),pos(70)),(pos(70),pos(391,16,119))]
    for (arr, diag), (start, end) in zip(matrices, pairs, strict=True):
        stroke_preview(draw, arr, start, end, diag, max(float(np.max(np.abs(arr))), 1e-12))
        for x, low, high in (start, end):
            draw.line((x,low,x,high), fill=(61,70,72),width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build(root):
    checkpoint = root / "best_model" / "model.safetensors"
    arrays, fingerprint = read_checkpoint(checkpoint)
    config = json.loads((checkpoint.parent / "config.json").read_text())
    with (root / "Data" / "label_to_id_mapping.csv").open(newline="", encoding="utf-8-sig") as file:
        labels = [r["label"] for r in sorted(csv.DictReader(file), key=lambda r:int(r["id"]))]
    stages, records, seen = [], [], set()
    def stage(name, kind, specs):
        panels, thumbnails = [], []
        for title, keys, role in specs:
            key = next((k for k in keys if k in arrays), None)
            if key is None:
                raise KeyError(keys)
            values = arrays[key]
            diag = values.ndim == 1
            if not diag:
                values = values.reshape(values.shape[0], -1)
            rows = len(values)
            cols = rows if diag else values.shape[1]
            panels.append(len(records))
            thumbnails.append((values, diag))
            records.append(dict(name=title,key=key,role=role,diagonal=diag,rows=rows,cols=cols,
                                n=values.size, pos=int((values>0).sum()),neg=int((values<0).sum()),
                                max=float(np.abs(values).max()),
                                data=base64.b64encode(values.astype("<f4",copy=False).tobytes()).decode("ascii")))
            seen.add(key)
        stages.append(dict(name=name,kind=kind,panels=panels,
                           n=sum(records[j]["n"] for j in panels),preview=preview(thumbnails, kind)))
    stage("Patch-Projektion","input",[
        ("Patch → Embedding",["vit.embeddings.patch_embeddings.projection.weight"],"patch")])
    for layer in range(config["num_hidden_layers"]):
        old = f"vit.encoder.layer.{layer}."
        new = f"vit.layers.{layer}."
        def pair(title, old_name, new_name, role):
            return title,[old+old_name+".weight",new+new_name+".weight"],role
        stage(f"Block {layer+1:02d}", "block",[
            pair("LayerNorm vor Attention","layernorm_before","layernorm_before","norm"),
            pair("Query-Projektion","attention.attention.query","attention.q_proj","q"),
            pair("Key-Projektion","attention.attention.key","attention.k_proj","k"),
            pair("Value-Projektion","attention.attention.value","attention.v_proj","v"),
            pair("Attention-Ausgang","attention.output.dense","attention.o_proj","attout"),
            pair("LayerNorm vor MLP","layernorm_after","layernorm_after","norm"),
            pair("MLP · Expansion","intermediate.dense","mlp.fc1","expand"),
            pair("MLP · Reduktion","output.dense","mlp.fc2","reduce")])
    stage("Klassifikator","output",[
        ("Finale LayerNorm",["vit.layernorm.weight"],"norm"),
        ("Merkmale → Gesten",["classifier.weight"],"class")])
    omitted = {k for k in arrays if k.endswith(".weight")} - seen
    if omitted:
        raise ValueError(f"Unerfasste Gewichte: {sorted(omitted)}")
    assert len(labels)==records[-1]["rows"]
    return dict(stages=stages,matrices=records,labels=labels,sha=fingerprint,
                patch=config["patch_size"],hidden=config["hidden_size"],
                heads=config["num_attention_heads"],blocks=config["num_hidden_layers"])


TEMPLATE = r'''<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light">
<title>Gewichte im Netz · DeiT-Tiny</title>
<style>
:root{--ink:#172a2c;--muted:#52656a;--line:#d6dcd7;--paper:#f6f5f0;--card:#fdfcf8;--blue:#276bc4;--orange:#d66b19;--serif:Georgia,'Times New Roman',serif;--sans:Inter,'Segoe UI',sans-serif;--mono:'Cascadia Mono',Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.45 var(--sans)}button,select,input{font:inherit;color:inherit}button,select,input[type=range],label.check{cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #08788b;outline-offset:3px}button:hover{border-color:#74898a}button{background:var(--card);border:1px solid var(--line);border-radius:8px}main{max-width:1450px;padding:32px clamp(16px,4vw,70px) 25px;margin:auto}header{display:flex;justify-content:space-between;align-items:end;gap:25px;border-bottom:1px solid #aebcb7;padding-bottom:22px}.eyebrow,.smallcaps{font-size:11px;letter-spacing:.13em;text-transform:uppercase;font-weight:650;color:var(--muted)}h1,h2,h3,p{margin:0}h1{font:clamp(38px,5vw,71px)/1.07 var(--serif);letter-spacing:-.05em;margin:8px 0 7px}h2{font:clamp(26px,3vw,40px)/1.15 var(--serif);letter-spacing:-.04em}header p,.intro,.note{color:var(--muted)}.stat{text-align:right;font-size:13px;color:var(--muted);white-space:nowrap}.stat strong{display:block;color:var(--ink);font:clamp(26px,3vw,40px)/1.12 var(--mono);letter-spacing:-.06em}.legend,.hrow,.controls,.checkset,.crumb{display:flex;align-items:center;gap:14px;flex-wrap:wrap}.legend{gap:20px;font-size:13px;color:var(--muted);padding:16px 0 18px}.legend span{display:inline-flex;align-items:center;gap:7px}.swatch{width:24px;border-top:3px solid currentColor}.neg{color:var(--blue)}.pos{color:var(--orange)}.hrow{justify-content:space-between;gap:12px}.intro{margin:6px 0 16px}.network{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:18px 22px;margin-top:8px}.stage{text-align:left;position:relative;display:flex;flex-direction:column;justify-content:space-between;padding:11px 12px 8px;min-width:0;background:var(--card);box-shadow:0 2px 3px #1e313006;transition:box-shadow .12s,transform .12s}.stage:hover{transform:translateY(-2px);box-shadow:0 5px 15px #1e313013}.stage b{font-size:15px}.stage .number{font:10px var(--mono);color:var(--muted);margin-right:6px}.stage img{width:100%;height:auto;max-height:70px;object-fit:fill;display:block;margin:8px 0}.stagefoot{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font:11px var(--mono)}.stage.flowright::after,.stage.flowleft::after,.stage.flowdown::after{position:absolute;color:#718783;pointer-events:none;font:14px var(--mono)}.stage.flowright::after{content:'→';right:-17px;top:48%}.stage.flowleft::after{content:'←';left:-17px;top:48%}.stage.flowdown::after{content:'↓';bottom:-18px;left:48%}.note{font-size:13px}.overviewnote{margin:16px 0}.meta{border-top:1px solid var(--line);margin-top:20px;padding:14px 0 0;color:var(--muted);font-size:12px}.meta summary{cursor:pointer;width:fit-content}.meta p{margin:8px 0 0;max-width:95ch}.crumb{margin:0 0 10px;color:var(--muted);font-size:13px}.crumb button{padding:5px 11px}.scope{display:flex;gap:8px;flex-wrap:wrap}.scope select{padding:6px 9px;border:1px solid var(--line);background:var(--card);border-radius:6px;max-width:100%}.workspace{display:grid;grid-template-columns:minmax(0,1fr) 255px;gap:14px;margin-top:15px}.plotcard,.inspector{border:1px solid var(--line);background:var(--card);border-radius:10px;overflow:hidden}.plotbar{display:flex;justify-content:space-between;gap:10px;padding:11px 15px;border-bottom:1px solid var(--line);font-size:12px;color:var(--muted)}#plot{width:100%;height:clamp(305px,44vh,540px);display:block;touch-action:manipulation}.plotfooter{min-height:37px;padding:8px 14px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}.inspector{padding:14px 16px}.inspector h3{font-size:15px;margin-bottom:12px}.control{display:block;font-size:12px;color:var(--muted);margin:12px 0 7px}.inspector input[type=range]{width:100%;accent-color:#345d62}.checkset{gap:12px}.check{font-size:13px;display:inline-flex;align-items:center;gap:4px}.check input{width:15px;height:15px}.check.blue input{accent-color:var(--blue)}.check.orange input{accent-color:var(--orange)}.nodeinputs{display:grid;grid-template-columns:1fr 1fr;gap:9px}.nodeinputs input{width:100%;border:1px solid var(--line);border-radius:5px;padding:6px 7px;background:white}.reset{margin-top:12px;padding:5px 9px;font-size:12px}.exact{margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font:12px/1.55 var(--mono);overflow-wrap:anywhere}.rank{display:flex;gap:7px;flex-wrap:wrap;margin-top:8px}.rank button{padding:4px 8px;font:12px var(--mono)}#detail .intro{margin-bottom:8px}.minor{display:block;margin-top:13px;font-size:12px;color:var(--muted)}#detail[hidden],#overview[hidden]{display:none}
@media(max-width:890px){.network{grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.stage{grid-column:auto!important;grid-row:auto!important}.stage::after{display:none}.workspace{grid-template-columns:minmax(0,1fr) 215px}}
@media(max-width:640px){main{padding-top:17px}header{align-items:flex-start;flex-direction:column;gap:10px}.stat{text-align:left}.stat strong{font-size:20px;display:inline;padding-right:6px}.network{grid-template-columns:repeat(2,minmax(0,1fr))}.workspace{grid-template-columns:1fr}.legend{gap:10px 16px}.stage{padding:9px}.scope{width:100%}.scope select{max-width:100%}.plotbar{flex-wrap:wrap}.inspector{display:block}}
.overcontrols{display:flex;align-items:center;gap:12px 22px;flex-wrap:wrap;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:10px 0;margin:8px 0 16px;font-size:12px;color:var(--muted)}.overfield{display:flex;align-items:center;gap:7px}.overfield input,.overfield select{background:var(--card);border:1px solid var(--line);border-radius:5px;padding:4px 6px}.overfield input{width:78px}.overcontrols input[type=checkbox]{width:14px;height:14px}.overcontrols #overCount{margin-left:auto;font:12px var(--mono)}.stage canvas{width:100%;height:auto;max-height:70px;margin:8px 0;display:block}.stage.dimmed{opacity:.55}
</style></head>
<body><main><header><div><div class="eyebrow">DeiT-Tiny &nbsp;/&nbsp; HaGRID</div><h1>Gewichte im Netz</h1><p id="subtitle"></p></div><div class="stat"><strong id="total"></strong> gelernte Verbindungen</div></header>
<div class="legend"><span><i class="swatch neg"></i>Negativ</span><span><i class="swatch pos"></i>Positiv</span><span><svg width="37" height="13" aria-hidden="true"><path d="M1 7h8m3 0h8m3 0h13" stroke="#52656a" fill="none"/><path d="M12 7h8" stroke="#52656a" stroke-width="2.7"/><path d="M23 7h13" stroke="#52656a" stroke-width="5"/></svg>Breiter = größerer Betrag</span></div>
<section id="overview"><h2>Das ganze Netz</h2><p class="intro">Wähle eine Stufe, um ihre Matrizen zu öffnen und einzelne Verbindungen zu untersuchen.</p><div class="overcontrols"><div class="checkset"><label class="check blue"><input type="checkbox" id="allNeg" checked> Negativ</label><label class="check orange"><input type="checkbox" id="allPos" checked> Positiv</label></div><label class="overfield">Mindestbetrag <input id="allMin" type="number" min="0" step="0.01" value="0"></label><label class="overfield">Linienbreite <select id="scaleMode"><option value="local">Je Matrix</option><option value="global">Netzweit vergleichbar</option></select></label><span id="overCount" aria-live="polite"></span></div>
<div id="network" class="network"></div><p class="note overviewnote">Die Miniaturen zeichnen jede Kante. In der Gesamtansicht überlagern sich viele Linien. Für den Vergleich zwischen Schichten wähle „Netzweit vergleichbar“.</p></section>
<section id="detail" hidden><div class="crumb"><button id="back">← Gesamtes Netz</button><span id="where"></span></div><div class="hrow"><h2 id="title"></h2><div class="scope"><select id="stageSelect" aria-label="Netzstufe"></select><select id="matrixSelect" aria-label="Gewichtsmatrix"></select></div></div><p class="intro" id="description"></p>
<div class="workspace"><div class="plotcard"><div class="plotbar"><b id="shape"></b><span id="count" aria-live="polite"></span></div><canvas id="plot" role="img" aria-label="Verbindungsgraph der gewählten Matrix"></canvas><div class="plotfooter" id="hover">Klicke links oder rechts auf einen Knoten, um seine Verbindungen zu isolieren.</div></div>
<aside class="inspector"><h3>Kanten filtern</h3><div class="checkset"><label class="check blue"><input type="checkbox" id="negative" checked> Negativ</label><label class="check orange"><input type="checkbox" id="positive" checked> Positiv</label></div>
<label class="control" for="threshold">Mindestbetrag &nbsp;<b id="thresholdValue">0</b></label><input id="threshold" type="range" min="0" max="1000" step="1" value="0">
<div class="nodeinputs"><label class="control">Quelle<input id="source" type="number" min="0" placeholder="Alle"></label><label class="control">Ziel<input id="target" type="number" min="0" placeholder="Alle"></label></div><button id="reset" class="reset">Filter zurücksetzen</button><div class="exact" id="exact"></div></aside></div>
<div class="minor">Stärkste sichtbare Verbindungen auswählen</div><div class="rank" id="rank"></div></section>
<details class="meta"><summary>Modell und Darstellung</summary><p id="method"></p><p id="hash"></p></details></main>
<script type="application/json" id="model">__MODEL_DATA__</script>
<script>
'use strict';
const model=JSON.parse(document.getElementById('model').textContent);
document.getElementById('model').remove();
const $=id=>document.getElementById(id);
const fmt=new Intl.NumberFormat('de-DE');
const n=v=>fmt.format(v);
const decimals=(v,d=4)=>v.toLocaleString('de-DE',{minimumFractionDigits:d,maximumFractionDigits:d});
const signed=v=>(v>0?'+':'')+decimals(v,6);
const total=model.matrices.reduce((v,m)=>v+m.n,0);
$('total').textContent=n(total);
$('subtitle').textContent=model.blocks+' Transformer-Blöcke · '+model.hidden+' Merkmale · '+model.labels.length+' Gestenklassen';
$('method').textContent='Erfasst sind sämtliche Projektions- und MLP-Gewichte, der Klassifikationskopf sowie die gelernten diagonalen Skalierungen der LayerNorm. Patch-Gewichte werden über die Bildpositionen geteilt und hier einmal gezählt. Bias, CLS-Token und Positionsvektoren sind additive Parameter. Residualpfade und die bildabhängige Attention besitzen keine feste trainierte Kantenmatrix. Die grauen Verbindungen der Miniaturen zeigen den Signalfluss schematisch.';
$('hash').textContent='Checkpoint: best_model/model.safetensors · SHA-256 '+model.sha;
const cache=new Map();
let si=0,mi=0,m,values,sorted,drawVersion=0,active=false,coords=null;
function option(parent,value,text){const o=new Option(text,value);parent.add(o)}
model.stages.forEach((stage,i)=>{
 option($('stageSelect'),i,stage.name);
 const button=document.createElement('button'); const row=Math.floor(i/5),step=i%5,reverse=row%2===1;
 button.className='stage'+(i===model.stages.length-1?'':step===4?' flowdown':reverse?' flowleft':' flowright');
 button.style.gridRow=row+1;button.style.gridColumn=reverse?5-step:step+1;
 button.innerHTML='<div><span class="number">'+String(i).padStart(2,'0')+'</span><b>'+stage.name+'</b></div><img alt="" src="data:image/png;base64,'+stage.preview+'"><div class="stagefoot"><span>'+n(stage.n)+' Kanten</span><span aria-hidden="true">↗</span></div>';
 button.onclick=()=>openStage(i);$('network').append(button);
});
const globalMax=Math.max(...model.matrices.map(matrix=>matrix.max));
const rawCache=new Map();
function rawMatrix(id){
 if(rawCache.has(id))return rawCache.get(id);
 const s=atob(model.matrices[id].data),bytes=new Uint8Array(s.length);
 for(let i=0;i<s.length;i++)bytes[i]=s.charCodeAt(i);
 const a=new Float32Array(bytes.buffer);rawCache.set(id,a);return a;
}
function geometry(kind){
 const p=(x,low=24,high=110)=>[x,low,high];
 if(kind==='input')return [[p(15,4,130),p(391,29,106)]];
 if(kind==='output')return [[p(12),p(70)],[p(70),p(391,16,119)]];
 return [[p(8),p(30)],[p(30),p(103,5,39)],[p(30),p(103,49,83)],
 [p(30),p(103,93,127)],[p(145),p(201)],[p(213),p(236)],
 [p(236),p(313,5,128)],[p(313,5,128),p(401)]];
}
function previewFiltered(canvas,stage,min,negative,positive,scale){
 const ctx=canvas.getContext('2d');const factor=.55;canvas.width=Math.ceil(410*factor);canvas.height=Math.ceil(136*factor);
 ctx.fillStyle='#fdfcf8';ctx.fillRect(0,0,canvas.width,canvas.height);
 const paths=geometry(stage.kind);let totalShown=0;
 if(stage.kind==='block'){
  ctx.strokeStyle='#a0a4a2';ctx.lineWidth=1;
  for(const yy of [22,66,110]){ctx.beginPath();ctx.moveTo(103*factor,yy*factor);ctx.lineTo(132*factor,67*factor);ctx.lineTo(145*factor,67*factor);ctx.stroke()}
  ctx.beginPath();ctx.moveTo(201*factor,67*factor);ctx.lineTo(213*factor,67*factor);ctx.stroke();
 }
 stage.panels.forEach((id,j)=>{
  const matrix=model.matrices[id], vals=rawMatrix(id),[from,to]=paths[j];
  const sx=Math.round(from[0]*factor),tx=Math.round(to[0]*factor);
  const a=Math.round(from[1]*factor),b=Math.round(from[2]*factor),c=Math.round(to[1]*factor),d=Math.round(to[2]*factor);
  const H=d-c+1,visible=new Float32Array((b-a+1)*H);
  const src=Uint16Array.from({length:matrix.cols},(_,i)=>Math.round(i*(b-a)/Math.max(1,matrix.cols-1))*H);
  const dst=Uint16Array.from({length:matrix.rows},(_,i)=>Math.round(i*(d-c)/Math.max(1,matrix.rows-1)));
  for(let i=0;i<vals.length;i++){
   const w=vals[i],abs=Math.abs(w);
   if(abs<min||(w<0&&!negative)||(w>0&&!positive)||(!negative&&!positive))continue;
   totalShown++;
   const bucket=matrix.diagonal?src[i]+dst[i]:src[i%matrix.cols]+dst[Math.floor(i/matrix.cols)];
   if(abs>=Math.abs(visible[bucket]))visible[bucket]=w;
  }
  const glyphs=[];
  visible.forEach((v,i)=>{if(v!==0)glyphs.push(i)});
  glyphs.sort((i,j)=>Math.abs(visible[i])-Math.abs(visible[j]));
  const reference=(scale==='global'?globalMax:matrix.max)||1;
  for(const i of glyphs){
   const w=visible[i],ratio=Math.abs(w)/reference,ink=w<0?[43,107,190]:[219,108,27];
   const alpha=.10+.90*ratio**.72;
   ctx.strokeStyle='rgb('+ink.map((v,k)=>Math.round([253,252,248][k]*(1-alpha)+v*alpha)).join(',')+')';
   ctx.lineWidth=.5+3.1*ratio;ctx.beginPath();ctx.moveTo(sx,a+Math.floor(i/H));ctx.lineTo(tx,c+i%H);ctx.stroke();
  }
  ctx.strokeStyle='#45555a';ctx.lineWidth=1;for(const [x,y,z] of [[sx,a,b],[tx,c,d]]){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,z);ctx.stroke()}
 });
 return totalShown;
}
let overviewVersion=0;
function overviewFilter(){
 const version=++overviewVersion,neg=$('allNeg').checked,pos=$('allPos').checked;
 const min=Math.max(0,$('allMin').valueAsNumber||0),scale=$('scaleMode').value;
 let count=0;const cards=[...document.querySelectorAll('.stage')];const original=neg&&pos&&min===0&&scale==='local';
 $('overCount').textContent='Wird gezeichnet …';
 function next(i){
  if(version!==overviewVersion)return;
  if(i===cards.length){$('overCount').textContent=n(count)+' sichtbar';return;}
  const st=model.stages[i],card=cards[i],img=card.querySelector('img');let cn=card.querySelector('canvas'),shown=st.n;
  if(original){img.style.display='block';if(cn)cn.style.display='none'}
  else{if(!cn){cn=document.createElement('canvas');cn.setAttribute('aria-hidden','true');img.after(cn)}img.style.display='none';cn.style.display='block';shown=previewFiltered(cn,st,min,neg,pos,scale)}
  count+=shown;card.classList.toggle('dimmed',shown===0);card.querySelector('.stagefoot span').textContent=n(shown)+' Kanten';requestAnimationFrame(()=>next(i+1));
 }
 next(0);
}
$('overCount').textContent=n(total)+' sichtbar';
for(const id of ['allNeg','allPos','allMin','scaleMode'])$(id).addEventListener('input',overviewFilter);


function getMatrix(id){
 if(!cache.has(id)){
  const a=rawMatrix(id), order=Uint32Array.from(a,(_,i)=>i);
  order.sort((i,j)=>Math.abs(a[i])-Math.abs(a[j]));
  if(cache.size>=6)cache.delete(cache.keys().next().value);
  cache.set(id,{a,order});
 }return cache.get(id);
}
const descriptions={
 patch:'Jeder RGB-Pixel eines Patches ist mit jedem Embedding-Kanal verbunden. Dieselben Gewichte gelten für alle Patches.',
 norm:'Jeder normalisierte Kanal hat genau einen gelernten Skalierungsfaktor. Die Kanten verlaufen diagonal von Kanal i zu Kanal i.',
 q:'Die Query-Projektion überführt die Token-Merkmale in die Anfragekanäle der Attention-Köpfe.',
 k:'Die Key-Projektion überführt die Token-Merkmale in die Schlüsselkanäle der Attention-Köpfe.',
 v:'Die Value-Projektion überführt die Token-Merkmale in die Wertekanäle der Attention-Köpfe.',
 attout:'Diese Matrix mischt die Ausgabekanäle der Attention-Köpfe für den Residualpfad.',
 expand:'Die erste lineare MLP-Schicht erweitert die Token-Repräsentation. Jeder Eingangskanal ist mit jedem MLP-Neuron verbunden.',
 reduce:'Die zweite lineare MLP-Schicht führt die MLP-Neuronen zurück auf die Breite der Token-Repräsentation.',
 class:'Jede Verbindung gewichtet ein finales CLS-Merkmal für den Score einer Gestenklasse vor Softmax.'};
function openStage(index, selected){
 active=true;si=index;const st=model.stages[si];$('overview').hidden=true;$('detail').hidden=false;
 $('stageSelect').value=index;$('matrixSelect').replaceChildren();st.panels.forEach(id=>option($('matrixSelect'),id,model.matrices[id].name));
 const defaultPanel=st.kind==='block'?st.panels[1]:st.panels.at(-1);
 selectMatrix(selected??defaultPanel);
}
function defaultFilters(){
 delete $('threshold').dataset.exact;
 $('source').value='';$('target').value='';$('negative').checked=true;$('positive').checked=true;$('threshold').value=0;
}
function selectMatrix(id){
 mi=id;m=model.matrices[id];const entry=getMatrix(id);values=entry.a;sorted=entry.order;
 $('matrixSelect').value=id;$('where').textContent=model.stages[si].name;
 $('title').textContent=m.name;$('description').textContent=descriptions[m.role];
 $('shape').textContent=n(m.cols)+' Quellen  →  '+n(m.rows)+' Ziele';
 $('source').max=m.cols-1;$('target').max=m.rows-1;defaultFilters();
 const globalMin=Math.max(0,$('allMin').valueAsNumber||0);
 const limit=Math.max(m.max,globalMin,1e-12);$('threshold').dataset.limit=limit;
 $('threshold').value=Math.round(1000*globalMin/limit);
 $('threshold').dataset.exact=globalMin;
 $('negative').checked=$('allNeg').checked;$('positive').checked=$('allPos').checked;
 render();
}
function indexPair(i){return m.diagonal?[i,i]:[i%m.cols,Math.floor(i/m.cols)]}
function nodeName(which,i){
 if(which==='target'&&m.role==='class')return model.labels[i];
 if(which==='source'&&m.role==='patch'){const p=model.patch;return ['R','G','B'][Math.floor(i/(p*p))]+'['+Math.floor(i/p)%p+','+i%p+']'}
 if(which==='target'&&['q','k','v'].includes(m.role)){const d=model.hidden/model.heads;return 'Kopf '+(Math.floor(i/d)+1)+' · '+i%d}
 return String(i);
}
function selectEdge(i){
 const [a,b]=indexPair(i);$('source').value=a;$('target').value=b;render();
}
function sideLabels(){return m.role==='class'?['CLS-Merkmale','Gesten']:m.role==='patch'?['RGB-Patch','Embedding']:m.role==='expand'?['Merkmale','MLP-Neuronen']:m.role==='reduce'?['MLP-Neuronen','Merkmale']:['Quellkanäle','Zielkanäle']}
function readIndex(id,max){
 const control=$(id);if(control.value==='')return -1;
 const val=control.valueAsNumber;if(!Number.isInteger(val)||val<0||val>=max)return -2;
 return val;
}
function render(){
 if(!active)return;
 const token=++drawVersion,canvas=$('plot'),r=canvas.getBoundingClientRect(),width=r.width,height=r.height;
 if(width<1||height<1)return;
 const dpr=Math.min(window.devicePixelRatio||1,2);
 canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
 const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
 const left=width<500?52:78,right=width-(width<500?61:84),top=39,bottom=height-28;
 const sy=i=>top+(bottom-top)*(m.cols===1?.5:i/(m.cols-1)),ty=i=>top+(bottom-top)*(m.rows===1?.5:i/(m.rows-1));
 coords={left,right,top,bottom};
 const source=readIndex('source',m.cols),target=readIndex('target',m.rows);
 const min=$('threshold').dataset.exact!==undefined?Number($('threshold').dataset.exact):Number($('threshold').dataset.limit)*Number($('threshold').value)/1000,neg=$('negative').checked,pos=$('positive').checked;
 $('thresholdValue').textContent=decimals(min);
 let items=[];
 const invalid=source===-2||target===-2;
 if(!invalid){
  for(const i of sorted){
   const w=values[i];if(Math.abs(w)<min||(w<0&&!neg)||(w>0&&!pos)||(!neg&&!pos))continue;
   if(source>=0&&(m.diagonal?i:i%m.cols)!==source)continue;
   if(target>=0&&(m.diagonal?i:Math.floor(i/m.cols))!==target)continue;
   items.push(i);
  }
 }
 $('count').textContent=n(items.length)+' / '+n(m.n)+' Kanten';
 $('rank').replaceChildren();
 for(const i of items.slice(-4).reverse()){
  const [a,b]=indexPair(i);const btn=document.createElement('button');
  btn.textContent=a+' → '+nodeName('target',b)+'   '+signed(values[i]);btn.onclick=()=>selectEdge(i);$('rank').append(btn);
 }
 let exact='Max. |w| hier = '+decimals(m.max,6)+' · Breite '+($('scaleMode').value==='global'?'netzweit':'je Matrix');
 if(invalid)exact='Gültige Indizes: Quelle 0–'+(m.cols-1)+', Ziel 0–'+(m.rows-1)+'.';
 else if(source>=0&&target>=0){
  if(m.diagonal&&source!==target)exact='Zwischen diesen Kanälen gibt es keine gelernte Kante.';
  else{const id=m.diagonal?source:target*m.cols+source;exact=nodeName('source',source)+' → '+nodeName('target',target)+' · w = '+signed(values[id]);}
 }
 $('exact').textContent=exact;
 $('hover').textContent=items.length?'Klicke am linken oder rechten Rand auf einen Knoten, um seine Verbindungen zu isolieren.':'Für diese Auswahl sind keine Kanten sichtbar.';
 const names=sideLabels();
 function nodes(side,count,x,yAt,selected){
  ctx.fillStyle='#44575b';ctx.font='12px Segoe UI, sans-serif';ctx.textAlign=side==='source'?'left':'right';
  ctx.fillText(names[side==='source'?0:1],side==='source'?12:width-12,19);
  ctx.strokeStyle='#82908d';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();
  const labels=new Set(count<=8?Array.from({length:count},(_,i)=>i):[0,Math.floor((count-1)/2),count-1]);
  if(selected>=0){for(const i of labels){if(i!==selected&&Math.abs(yAt(i)-yAt(selected))<15)labels.delete(i)}labels.add(selected)}
  for(const i of labels){
   const y=yAt(i);ctx.fillStyle=i===selected?'#172a2c':'#52656a';ctx.beginPath();ctx.arc(x,y,i===selected?4:2.5,0,2*Math.PI);ctx.fill();
   ctx.font=(i===selected?'bold ':'')+'11px Segoe UI, sans-serif';ctx.textAlign=side==='source'?'right':'left';
   ctx.fillText(nodeName(side,i),x+(side==='source'?-7:7),y+3.5);
  }
 }
 function finish(){
  nodes('source',m.cols,left,sy,source);nodes('target',m.rows,right,ty,target);
  canvas.dataset.drawn=String(items.length);
 }
 let now=0;delete canvas.dataset.drawn;
 const isolated=source>=0||target>=0||items.length<400;
 function batch(){
  if(token!==drawVersion||!active)return;
  const end=Math.min(now+7500,items.length);
  for(;now<end;now++){
   const i=items[now],w=values[i],a=m.diagonal?i:i%m.cols,b=m.diagonal?i:Math.floor(i/m.cols);
   const ratio=Math.abs(w)/(($('scaleMode').value==='global'?globalMax:m.max)||1),opacity=isolated?.23+.77*ratio:.028+.62*ratio*ratio;
   ctx.strokeStyle=w<0?'rgba(39,107,196,'+opacity+')':w>0?'rgba(221,105,24,'+opacity+')':'rgba(115,120,119,0.12)';
   ctx.lineWidth=.25+5.25*ratio;ctx.beginPath();ctx.moveTo(left,sy(a));ctx.lineTo(right,ty(b));ctx.stroke();
  }
  if(now<items.length)requestAnimationFrame(batch);else finish();
 }
 requestAnimationFrame(batch);
}
function nearest(e){
 if(!coords)return null;const box=$('plot').getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
 const {left,right,top,bottom}=coords;if(y<top-8||y>bottom+8)return null;
 const side=Math.abs(x-left)<35?'source':Math.abs(x-right)<35?'target':null;if(!side)return null;
 const max=(side==='source'?m.cols:m.rows)-1;return [side,Math.max(0,Math.min(max,Math.round((y-top)/(bottom-top)*max)))];
}
$('plot').addEventListener('pointermove',e=>{const p=nearest(e);$('plot').style.cursor=p?'crosshair':'default';if(p)$('hover').textContent=(p[0]==='source'?'Quelle ':'Ziel ')+p[1]+' · '+nodeName(...p)+' · Zum Auswählen klicken.';else $('hover').textContent='Klicke am linken oder rechten Rand auf einen Knoten, um seine Verbindungen zu isolieren.'});
$('plot').addEventListener('click',e=>{const p=nearest(e);if(p){$(p[0]).value=p[1];render()}});
$('back').onclick=()=>{active=false;drawVersion++;$('detail').hidden=true;$('overview').hidden=false;document.querySelectorAll('.stage')[si].focus()};
$('stageSelect').onchange=e=>openStage(Number(e.target.value));
$('matrixSelect').onchange=e=>selectMatrix(Number(e.target.value));
$('reset').onclick=()=>{defaultFilters();render()};
$('threshold').addEventListener('input',()=>{delete $('threshold').dataset.exact});
for(const id of ['negative','positive','source','target','threshold'])$(id).addEventListener('input',render);
let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(render,90)});
</script></body></html>
'''


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    payload = build(root)
    page = TEMPLATE.replace("__MODEL_DATA__",json.dumps(payload,separators=(",",":"),ensure_ascii=True))
    output = root / "Gewichtsgraph.html"
    output.write_text(page,encoding="utf-8")
    print(output, sum(m["n"] for m in payload["matrices"]), "Verbindungen")

