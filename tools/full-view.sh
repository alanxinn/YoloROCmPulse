#!/usr/bin/env bash
# Build an offline snapshot, no port or web server required.
set -euo pipefail
cd "$(dirname "$0")/.."
p=runs/full
{
cat <<'HTML'
<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ROCm 全量训练 · 队列与指标</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#152739;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:28px 22px}small,footer{color:#536a7d}h1{font-size:26px;line-height:1.4;margin:5px 0}h2{font-size:18px;margin:8px 0 12px}header,.bar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
.card{background:white;border:1px solid #dfe6ec;border-radius:14px;padding:16px 20px;margin:16px 0}#summary,.grid,#numbers{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}#summary{margin:20px 0}#summary>div{padding:12px 14px;background:#142d40;color:#c6d6e3;border-radius:10px}#summary strong{color:white}strong{display:block;font-size:23px;font-weight:640;font-variant-numeric:tabular-nums}.grid{grid-template-columns:1fr 1fr}#numbers{margin:18px 0}svg{width:100%;display:block}svg text{font-size:11px;fill:#536a7d}b{font-weight:600}.scroll{max-height:530px;overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:9px 12px;border-bottom:1px solid #e7edf0}th{position:sticky;top:0;background:#eaf1f6}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}select,input{max-width:100%;padding:8px;border:1px solid #bfd0dc;border-radius:6px;background:white;color:inherit}tr.selected,tbody tr:hover{background:#edf9f7}tbody tr{cursor:pointer}#note{font-size:14px;background:#f2f7fa;padding:10px 12px;border-left:3px solid #3c8098}footer{font-size:13px;padding-bottom:15px}@media(max-width:740px){.grid{grid-template-columns:1fr}#summary,#numbers{grid-template-columns:repeat(2,1fr)}main{padding:15px}strong{font-size:18px}}
</style>
<main><header><div><small>AMD RADEON PRO W7900D · ROCm</small><h1>全量训练进度与效果</h1></div><small id="stamp"></small></header>
<div id="summary"></div>
<section class="card" id="now" hidden><div class="bar"><b id="caption"></b><small id="speed"></small></div><progress id="progress" style="width:100%;height:14px;accent-color:#087b71"></progress></section>
<section class="card"><div class="bar"><h2 id="title"></h2><select id="models" aria-label="查看模型"></select></div><div id="numbers"></div>
<div class="grid"><div><b>损失曲线</b>　<small style="color:#087b71">● 训练</small>　<small style="color:#3866c5">● 验证</small><div id="loss"></div></div>
<div><b id="metric"></b>　<small style="color:#b05420">┄ 预训练基线</small><div id="score"></div></div></div>
<div id="note"></div></section>
<section class="card"><div class="bar"><h2>训练队列</h2><div><input id="search" placeholder="搜索模型或任务" aria-label="搜索"><select id="filter" aria-label="筛选状态"><option value="">全部状态</option></select></div></div>
<div class="scroll"><table><thead><tr><th>模型</th><th>任务</th><th>状态</th><th>Batch</th><th>轮次</th><th>指标</th><th>基线</th><th>最佳</th><th>最新</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer>此文件是生成时的快照。每组最多训练 100 轮，验证指标连续 10 轮未改善则早停。最佳值仅统计微调轮次。队列中的 batch 为计划起始值，显存不足时会缩小。不同任务的指标不可直接比较。曲线只统计实际完成的全量轮次。基线和微调均由本项目验证器测量，mAP 按 0 到 1 显示。</footer></main>
<script>
const $=id=>document.getElementById(id),csv=s=>atob(s).trim().split('\n').slice(1).filter(Boolean).map(x=>x.split(','));
HTML
echo "const time='$(date -u '+%F %T UTC')',data=csv('$(base64 -w0 "$p/status.csv")'),points={};"
run=$(awk -F, '$4=="active"{print $1;exit}' "$p/status.csv")
if [[ "$run" =~ ^[A-Za-z0-9_-]+$ ]]; then
  log="$p/logs/$run.log"
  [[ -s "$log" ]] || log="$p/baseline/$run.log"
  if [[ -s "$log" ]]; then
    echo "const progressText=atob('$(tail -n 30 "$log" | grep -E '^(train epoch=|val images=)' | tail -1 | base64 -w0 || :)');"
  fi
fi
while read -r id _; do
  if [[ -s "$p/$id/results.csv" && "$id" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "points['$id']=csv('$(base64 -w0 "$p/$id/results.csv")');"
  fi
done < "$p/control/plan"
cat <<'HTML'
const statuses={active:'运行中',queued:'已就绪',preparing_data:'准备数据',preparing_weights:'准备权重',finished:'已结束',failed:'出错',hold:'暂挂'};
const task={depth:'深度',pose:'姿态',detect:'检测',segment:'实例分割',semantic:'语义分割',classify:'分类',obb:'旋转框'};
const counts=(...s)=>data.filter(x=>s.includes(x[3])).length;
function item(a,b){return '<div>'+a+'<strong>'+b+'</strong></div>'}
$('stamp').textContent='快照时间  '+time;
$('summary').innerHTML=item('运行中',counts('active'))+item('已结束',counts('finished'))+item('已就绪',counts('queued'))+item('准备数据或权重',counts('preparing_data','preparing_weights'))+item('暂挂 / 出错',counts('hold')+' / '+counts('failed'));
const current=data.find(x=>x[3]==='active');
if(current){
 $('now').hidden=false;
 const line=typeof progressText==='string'?progressText.trim():'',p=line.match(/images=(\d+)\/(\d+)/),t=line.match(/epoch=(\d+)\//),rate=line.match(/images\/s=([\d.]+)/),mem=line.match(/used_MiB=(\d+)/);
 $('caption').textContent=current[0]+'　'+(t?'训练第 '+t[1]+' 轮':current[10]==='-'?'预训练权重验证':'验证或准备下一轮')+'　batch '+current[4];
 if(p){
 $('progress').max=+p[2];$('progress').value=+p[1];
 $('speed').textContent=p[1]+' / '+p[2]+' 张　'+(100*p[1]/p[2]).toFixed(1)+'%'+(rate?'　'+(+rate[1]).toFixed(1)+' 张/秒':'')+(mem?'　'+(mem[1]/1024).toFixed(1)+' GiB':'')
 }else $('progress').hidden=true;
}
for(const a of data)$('models').add(new Option(a[0],a[0]));
for(const [k,v] of Object.entries(statuses))$('filter').add(new Option(v,k));
function chart(el,sets,base){
 const vals=sets.flatMap(s=>s[0]);if(!vals.length){$(el).textContent='暂无完整轮次';return}
 const n=sets[0][0].length;if(Number.isFinite(base))vals.push(base);
 let lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max((hi-lo)*.13,hi*.008,.0001);lo-=pad;hi+=pad;
 const X=i=>60+390*i/Math.max(1,n-1),Y=y=>187-160*(y-lo)/(hi-lo);
 let h='<svg viewBox="0 0 474 225">';
 for(let i=0;i<5;i++){const v=lo+(hi-lo)*i/4;h+='<path d="M60 '+Y(v)+'H450" stroke="#dfe7eb"/><text x="52" y="'+(Y(v)+4)+'" text-anchor="end">'+v.toFixed(3)+'</text>'}
 if(Number.isFinite(base))h+='<path d="M60 '+Y(base)+'H450" stroke="#b05420" stroke-dasharray="5 4" stroke-width="2"/>';
 for(const [arr,color] of sets){h+='<polyline fill="none" stroke-width="2.4" stroke="'+color+'" points="'+arr.map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>';arr.forEach((v,i)=>{h+='<circle fill="'+color+'" cx="'+X(i)+'" cy="'+Y(v)+'" r="3"><title>第 '+(i+1)+' 轮 '+v.toFixed(5)+'</title></circle>'})}
 for(let i=0;i<n;i++)if(i===n-1||i%Math.ceil(n/8)===0)h+='<text x="'+X(i)+'" y="207" text-anchor="middle">'+(i+1)+'</text>';$(el).innerHTML=h+'</svg>';
}
function rows(){
 $('rows').replaceChildren();
 for(const x of data){
 if($('filter').value&&x[3]!==$('filter').value)continue;
 if(!(x[0]+x[1]+task[x[1]]).toLowerCase().includes($('search').value.toLowerCase()))continue;
 const tr=$('rows').insertRow();if(x[0]===$('models').value)tr.className='selected';
 for(const v of [x[0],task[x[1]],statuses[x[3]],x[4],x[6]+'/100',x[9],x[10],x[12],x[13]])tr.insertCell().textContent=v;
 tr.onclick=()=>{$('models').value=x[0];update();$('title').scrollIntoView({behavior:'smooth'})}
 }}
function update(){
 const x=data.find(v=>v[0]===$('models').value),p=(points[x[0]]||[]).filter(v=>v.length>=10),rev=x[1]==='depth';
 $('title').textContent=x[0]+' · '+task[x[1]]+' · '+x[2];
 $('numbers').innerHTML=item('完整轮次',p.length+' / 100')+item('基线',x[10])+item('最佳轮次',x[11])+item('最佳值',x[12])+item('最新值',x[13]);
 $('metric').textContent=x[9]+(rev?'  ↓ 越低越好':'  ↑ 越高越好');
 chart('loss',[[p.map(v=>+v[3]),'#087b71'],[p.map(v=>+v[4]),'#3866c5']]);
 chart('score',[[p.map(v=>+v[5]),'#087b71']],Number(x[10]));
 const delta=(+x[12]-Number(x[10]))*(rev?-1:1);
 $('note').textContent=p.length&&!Number.isFinite(delta)?'暂无同口径的基线。':p.length?'最佳值与预训练基线相比'+(delta>0?'改善 ':delta<0?'变差 ':'持平 ')+Math.abs(delta).toFixed(5)+'，最近一轮耗时 '+(+x[16]).toFixed(1)+' 秒。':statuses[x[3]]+'。尚无已完成的全量轮次。';rows()
}
$('filter').onchange=rows;$('search').oninput=rows;$('models').onchange=update;
$('models').value=(data.find(x=>x[3]==='active'&&+x[6])||data.find(x=>+x[6])||data[0])[0];update();
</script></html>
HTML
} > "$p/report.$$.html"
mv "$p/report.$$.html" "$p/report.html"
