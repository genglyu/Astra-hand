"""Generate a self-contained, keyboard accessible view of two diagnostic sweeps."""
import json
import sys
from pathlib import Path

from thumb_attention_stats import read

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>转笔的容错范围 · Wave 01</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f5;color:#1b3438;font:16px/1.6 system-ui,sans-serif;margin:0}
main{max-width:1100px;margin:32px auto;padding:0 4%}h1{font-size:clamp(24px,4vw,35px);margin:8px 0}p{margin:8px 0 16px}
section{background:white;border:1px solid #dce6e2;border-radius:12px;padding:16px 22px;margin:16px 0}
h2{font-size:17px;margin:0 0 8px}small,.muted{color:#536c70}b{color:#086858}
i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px}
.head,.line{display:flex;gap:12px;align-items:center;justify-content:space-between}
.track{position:relative;height:20px;display:flex;cursor:crosshair;touch-action:pan-y}
.track div{flex:1;box-shadow:inset 1px 0 #ffffff50}
.track:after{content:'';width:2px;height:28px;top:-4px;position:absolute;background:#192530;left:var(--at);pointer-events:none}
.line{margin:8px 0;font-variant-numeric:tabular-nums;font-size:14px}
input{width:100%;accent-color:#167d6c;margin:0}output{font-weight:bold;font-size:21px}
button{padding:4px 9px;color:#173d38;border:1px solid #c2d0cd;border-radius:6px;background:white;cursor:pointer}
#buttons{display:flex;flex-wrap:wrap;gap:6px}.head{flex-wrap:wrap}
@media(max-width:600px){main{margin:16px auto}section{padding:12px}.line{font-size:12px;gap:4px}}
</style><main><small>ASTRA HAND　/　WAVE 01　·　MuJoCo 仿真</small>
<h1>同一支笔，食指偏多少还能转稳？</h1>
<p>拨笔前保持相同起手，比较食指侧摆目标的微小偏差。每行 121 个实测仿真点，间隔 10 微弧度。两例均按失败现象选取，不能用来估算总体成功率。</p>
<div class="head"><output id="value"></output><div id="buttons"></div></div>
<input type="range" aria-label="食指目标偏差，微弧度" id="offset" min="-600" max="600" step="10" value="-100">
<div class="head"><small>−600</small><small>0</small><small>+600</small></div>
<div class="head"><small>点击色带或用方向键移动滑块</small><span><i style="background:#168773"></i>通过　<i style="background:#e7aa87"></i>未通过</span></div>
<div id="plots"></div>
<p class="muted">步长为物理积分间隔，控制周期固定为 1 毫秒。通过要求运动限制、转角与路径、惯性段和最终接稳四项同时达标。色块之间没有插值。</p>
<a href="scan.csv">逐点数据</a>　<a href="../../../research/pen/THUMB_MARGIN.md">实验说明</a></main>
<script>
const data=__DATA__,slider=document.querySelector('#offset'),plots=document.querySelector('#plots');
const nodes=[];
for(const seed of [5820154,5820017]){
const sec=document.createElement('section'); plots.append(sec);
sec.innerHTML='<h2>'+(seed===5820154?'阵风组':'混合扰动组')+'　<small>种子 '+seed+'</small></h2>';
for (const sub of [1,2,4]){
const points=data[seed][sub],line=document.createElement('div'),track=document.createElement('div');
line.className='line';track.className='track';
line.innerHTML='<span>'+1/sub+' ms　'+points.filter(p=>!p[1]).length+'/121 通过</span><strong></strong>';
for (const point of points){const cell=document.createElement('div');cell.style.background=point[1]?'#e7aa87':'#168773';track.append(cell)}
track.onclick=e=>{const r=track.getBoundingClientRect();slider.value=10*Math.floor(121*(e.clientX-r.left)/r.width)-600;draw()};
sec.append(line,track); nodes.push([line.lastChild,points]);
}}
function draw(){
 const u=Number(slider.value),j=(u+600)/10;
 document.querySelector('#value').textContent=(u>0?'+':'')+u+' 微弧度';
 plots.style.setProperty('--at',((j+.5)/121*100)+'%');
 for(const [label,points] of nodes){const [angle,fails]=points[j];label.textContent=angle.toFixed(1)+'°　'+(fails||'通过');label.style.color=fails?'#984b25':'#086858'}
}
for(const n of [-200,-100,0,100,200]){const b=document.createElement('button');b.textContent=(n>0?'+':'')+n;b.onclick=()=>{slider.value=n;draw()};document.querySelector('#buttons').append(b)}
slider.oninput=draw;draw();
</script></html>"""

def page(folder):
    rows=read(folder/'scan.csv')
    data={}
    for seed in ('5820154','5820017'):
        data[seed]={}
        for sub in ('1','2','4'):
            z=[r for r in rows if r['seed']==seed and r['sub']==sub]
            assert [int(r['urad']) for r in z]==list(range(-600,601,10))
            points=[]
            for r in z:
                misses=[label for k,label in [('turn','路径或转角'),('solo','惯性段'),('stable','接稳'),('safe','运动限制')] if r[k]=='0']
                assert bool(misses)==(r['passed']=='0')
                points.append([round(float(r['degrees']),2),'、'.join(misses)+('未过' if misses else '')])
            data[seed][sub]=points
    return PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    (folder/'scan.html').write_text(page(folder))
