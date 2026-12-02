const el=id=>document.getElementById(id);
let zh=new URLSearchParams(location.search).get('lang')==='zh', cases=[], selected=0, ready=false, phase='loading', result=null;
const tr=(en,cn)=>zh?cn:en;
const labels=[...document.querySelectorAll('[data-zh]')].map(node=>[node,node.textContent,node.dataset.zh]);
const messages={loading:['Loading scenes…','正在加载案例…'],offline:['Preview only · GPU or weights not configured.','当前为预览模式，尚未配置 GPU 或视觉权重。'],idle:['Ready. The first run may take several minutes.','可以运行。首次下载和加载模型可能需要几分钟。'],running:['Running on GPU. Generating and judging candidates…','GPU 推理中：生成候选并判断变化…'],done:['Live inference complete.','本次 GPU 推理完成。'],busy:['The GPU is busy. Please retry shortly.','GPU 正忙，请稍后重试。'],error:['Inference unavailable. Check GPU and model access, then retry.','推理未完成，请检查 GPU 和权重访问权限后重试。'],failed:['Could not load the scene library. Reload to retry.','未能加载案例，请刷新重试。']};
function node(tag,text){const element=document.createElement(tag);element.textContent=text;return element}
function paint(){
  document.documentElement.lang=zh?'zh-CN':'en';document.title=tr('Inference Lab','推理实验室')+' · Critique-then-Rerank';
  labels.forEach(([element,en,cn])=>element.textContent=tr(en,cn));el('language').textContent=tr('中文','EN');
  el('status').textContent=tr(...messages[phase]);el('run').disabled=!ready||phase==='running';
  [...el('cases').children].forEach((button,index)=>{button.lastChild.textContent=zh?cases[index].zh:cases[index].en;button.setAttribute('aria-pressed',String(index===selected));button.disabled=phase==='running'});
  const scene=cases[selected];if(scene){el('scene').textContent=scene.name;[el('before'),el('after')].forEach((image,index)=>{image.src=scene.media[index];image.alt=`${index?'T₂':'T₁'} · ${scene.name}`})}
  el('output').hidden=!result;if(!result)return;
  el('caption').textContent=result.captions[result.final];
  el('trace').replaceChildren(node('dt','Beam-15 · Top-1'),node('dd',result.captions[0]),node('dt','Stage 1 · '+(result.changed?tr('Changed','有变化'):tr('Unchanged','无变化'))),node('dd',`#${result.anchor+1} · ${result.captions[result.anchor]}`),node('dt','Stage 2'),node('dd',result.reranked?tr('Same-state reranking','同状态精排'):tr('Skipped','跳过')));
  el('pool').replaceChildren(...result.captions.map(text=>node('li',text)));
}
el('language').onclick=()=>{zh=!zh;paint()};
el('run').onclick=async()=>{
  if(!ready||phase==='running')return;
  result=null;phase='running';paint();
  try{const response=await fetch('api/run/'+encodeURIComponent(cases[selected].name),{method:'POST'});
    if(response.ok){result=await response.json();phase='done'}else phase=response.status===429?'busy':'error';
  }catch{phase='error'}paint();
};
paint();
try{
  const responses=await Promise.all(['cases.json',document.querySelector('meta[name="lab-status"]')?.content||'api/status'].map(url=>fetch(url)));
  if(responses.some(response=>!response.ok))throw Error('Configuration unavailable');
  const [manifest,status]=await Promise.all(responses.map(response=>response.json()));cases=manifest;ready=status.configured;phase=ready?'idle':'offline';
  cases.forEach((scene,index)=>{const button=node('button',''),image=document.createElement('img');button.type='button';image.src=scene.media[1];image.alt='';button.append(image,node('span',''));button.onclick=()=>{if(index===selected)return;selected=index;result=null;phase=ready?'idle':'offline';paint()};el('cases').append(button)});
}catch{phase='failed'}paint();
