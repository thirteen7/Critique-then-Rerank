const byId=id=>document.getElementById(id);
const names={levir:'LEVIR-CC',whu:'WHU-CDC',dubai:'DUBAI-CC'};
const metrics=['CIDEr-D','BLEU-4','METEOR','ROUGE-L','Sₘ*'];
const main={
  levir:[[138.95,65.55,40.46,75.85,80.20],[146.35,67.14,41.77,76.89,83.04],[147.65,69.35,41.92,77.41,84.08]],
  whu:[[159.30,76.09,49.23,82.86,91.87],[161.89,77.50,49.25,83.37,93.00],[162.35,78.15,49.58,83.50,93.40]],
  dubai:[[94.31,36.42,28.72,59.86,54.83],[117.00,45.47,32.63,65.20,65.08],[121.26,44.11,34.18,66.41,66.49]]
};
const betas={levir:0.12,whu:0,dubai:0.10};
const fixed=value=>value.toFixed(2);
const ceGreedy='RSCaMa (CE Greedy)';
const scstTop='SCST Beam-15 Top-1';
function table(label,headers,rows,highlight=true){
  return `<div class="tablebox" tabindex="0" role="region" aria-label="${label}"><table aria-label="${label}"><thead><tr>${headers.map(text=>`<th scope="col">${text}</th>`).join('')}</tr></thead><tbody>${rows.map((row,idx)=>`<tr class="${highlight&&idx===rows.length-1?'best':''}"><th scope="row">${row[0]}</th>${row.slice(1).map(value=>`<td>${value}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
export function renderMethod(tr,selected,onSelect,activeRoute,onRoute){
  const blocks=[
    [tr('Paired images','双时相影像'),'T₁ / T₂',tr('The generator and both judges read the paired observations of the same site.','生成器和两个阶段的判别模型都读取同一地点的两期影像。')],
    ['SCST RSCaMa','Beam-15',tr('The SCST-tuned decoder proposes up to 15 captions. The decision model selects from this pool without rewriting the text.','经 SCST 微调的解码器生成最多 15 条候选描述；判别模型从中选句，不改写文字。')],
    [tr('State gate','变化状态门'),'Elephant-1 · Stage 1',tr('The first adapter scores the full list with both images. The state of its highest-scoring caption fixes the route.','第一个适配器结合两期影像对完整列表评分；最高分候选句的状态决定推理路线。')],
    [tr('Return Stage 1 caption','直接返回 Stage 1 原句'),tr('Early exit','提前退出'),tr('When the anchor describes no change, the system returns it verbatim and skips Stage 2.','若锚定句描述无变化，系统直接返回原句，不执行 Stage 2。')],
    [tr('Fine-grained ranking','细节精排'),'Elephant-1 · Stage 2',tr('With two or more eligible captions, Stage 2 uses both images to compare objects, counts and spatial relations. A sole candidate returns directly; an empty subset falls back to the Stage 1 anchor.','有至少两个候选时，Stage 2 对照两期影像比较目标、数量与空间关系。只剩一句则直接返回；无候选则回退至 Stage 1 锚定句。')],
    [tr('Length calibration','长度校准'),'β',tr('Rank by log(max(p, 10⁻³⁰)) − β × word count. Select β on Val, then return the highest-scoring existing caption.','以 log(max(p, 10⁻³⁰)) − β × 词数排序。在 Val 选取 β，再输出得分最高的既有描述。')],
    [tr('Soft ranking','软排序'),tr('Supervision','监督'),tr('Soft targets derived from GT captions teach Stage 2 relative preferences within a changed candidate pool.','从 GT 描述得到软目标，监督第二阶段学习变化候选之间的相对偏好。')],
    [tr('Yes/No factuality','是/否事实核验'),tr('Verification','验证'),tr('A training-only verification objective uses mismatched image pairs to ground the judge in visual evidence.','训练时用错配影像构造核验任务，使判断依赖视觉证据。')],
    [tr('Projection LoRA','跨模态投影 LoRA'),tr('Adapter updates','适配器更新'),tr('Stage 2 updates the cross-modal projection and language adapters while keeping the visual encoder frozen.','Stage 2 更新跨模态投影和语言侧适配器，同时冻结视觉编码器。')],
    [tr('State and pairwise tasks','状态与成对偏好'),tr('Auxiliary supervision','辅助监督'),tr('Stage 1 trains primarily on listwise selection. Image-only state decisions and pairwise choices provide complementary supervision.','Stage 1 以列表选句为主，图像状态判别和成对比较提供辅助监督。')],
    [tr('Change subset','有变化子集'),tr('Filtered pool','筛选后的候选池'),tr('Remove no-change captions and duplicate text. Stage 2 cannot return a caption that reverses the state.','移除无变化描述和重复文本。Stage 2 不会选出反转状态的句子。')]
  ];
  const graph=byId('diagram');
  const button=(index,label=blocks[index][0])=>`<button type="button" class="flow-node" data-node="${index}" aria-controls="module-detail">${label}</button>`;
  const branch=(route,label,eyebrow,description,steps)=>`<article class="flow-lane ${route}"><div class="flow-lane-head"><h3><span aria-hidden="true" class="flow-lane-id">${route==='unchanged'?'A':'B'}</span>${label}</h3><span>${eyebrow}</span></div><div class="flow-steps">${steps}</div><p class="flow-evidence-label">${description}</p></article>`;
  graph.innerHTML=`<div class="flow-board"><div class="flow-toolbar"><span class="flow-micro"><i></i>${tr('Inference map','推理路线图')}</span><div class="flow-switch" role="group" aria-label="${tr('Highlight an inference branch','高亮推理分支')}"><span>${tr('Highlight a branch','高亮分支')}</span><button type="button" data-flow-route="unchanged" aria-controls="method-flow">${tr('Unchanged','无变化')}</button><button type="button" data-flow-route="changed" aria-controls="method-flow">${tr('Changed','有变化')}</button></div></div>
  <div id="method-flow" class="flow-map"><div class="flow-intake">
    <div class="flow-input"><span class="flow-micro">01 / T₁ · T₂</span>${button(0)}</div>
    <div class="flow-generator"><span class="flow-micro">02 / Beam-15</span><div class="flow-gen-head">${button(1)}</div></div>
  </div><div class="flow-arrow" aria-hidden="true"></div><article class="flow-gate"><span class="flow-micro">03 / Elephant-1</span><svg viewBox="0 0 48 48" width="48" height="48" aria-hidden="true"><path d="M24 2 46 24 24 46 2 24Z"/><path d="M24 11v14m0 0-9 9m9-9 9 9"/><circle cx="24" cy="24" r="3"/></svg>${button(2,tr('Stage 1 · State gate','Stage 1 · 变化状态门'))}<p>${tr('Scores the full list against both images.','对照两期影像，给完整候选列表评分。')}</p></article>
  <div class="flow-fork" aria-hidden="true"><span class="fork-in"></span><span class="fork-up"></span><span class="fork-down"></span><span class="fork-junction"></span></div><div class="flow-lanes">
  ${branch('unchanged',tr('Unchanged','无变化'),tr('Early exit','提前退出'),tr('Stage 2 skipped','跳过 Stage 2'),button(3))}
  ${branch('changed',tr('Changed','有变化'),tr('Same-state only','仅在同状态内'),tr('Return the selected change caption','返回选中的变化描述'),`${button(10)}<span aria-hidden="true">→</span>${button(4,tr('Stage 2 rerank','Stage 2 精排'))}<span aria-hidden="true">→</span>${button(5,tr('β · Length','β · 长度'))}`)}
  </div></div>
  <div class="flow-training"><div class="flow-training-title"><span class="flow-micro"><i></i>${tr('Training only','仅训练')}</span><p>${tr('Supervision updates the adapters.','这些监督信号用于更新适配器。')}</p></div><div><b>→ Stage 1</b><div class="flow-training-nodes">${button(9)}</div></div><div><b>→ Stage 2</b><div class="flow-training-nodes">${button(6)}${button(7)}${button(8)}</div></div></div>
  <div class="method-key"><a href="#cases">${tr('Inspect candidate scores in Cases','到案例区查看候选得分')} <span aria-hidden="true">↓</span></a><a href="assets/diagrams/inference-workflow.html" hreflang="en" target="_blank" rel="noopener">${tr('Open workflow viewer','打开流程查看器（英文）')} <span aria-hidden="true">↗</span></a></div></div>`;
  const nodes=[...graph.querySelectorAll('[data-node]')];
  const select=index=>{
    onSelect(index);nodes.forEach(node=>node.setAttribute('aria-pressed',String(Number(node.dataset.node)===index)));
    byId('module-detail').innerHTML=`<b>${blocks[index][0]} · ${blocks[index][1]}</b><p>${blocks[index][2]}</p>`;
  };
  nodes.forEach(node=>{node.onclick=node.onfocus=()=>select(Number(node.dataset.node));node.onpointerenter=event=>{if(event.pointerType==='mouse')select(Number(node.dataset.node))}});
  const routeButtons=[...graph.querySelectorAll('[data-flow-route]')];
  const showRoute=route=>{
    onRoute(route);byId('method-flow').dataset.route=route;
    routeButtons.forEach(node=>node.setAttribute('aria-pressed',String(node.dataset.flowRoute===route)));
  };
  routeButtons.forEach(node=>node.onclick=()=>{
    showRoute(node.dataset.flowRoute);
    select(node.dataset.flowRoute==='unchanged'?3:4);
  });
  showRoute(activeRoute);
  select(selected);
}
function curve(tr,key,record){
  const {points,best_beta:best}=record, optimum=points.find(row=>row.beta===best);
  const limits=field=>[Math.floor(Math.min(...points.map(row=>row[field]))),Math.ceil(Math.max(...points.map(row=>row[field])))];
  const bounds={cider:limits('cider'),bleu4:limits('bleu4')};
  const posX=beta=>60+beta*2600;
  const posY=(value,field)=>198-(value-bounds[field][0])/(bounds[field][1]-bounds[field][0]||1)*144;
  const plots=['cider','bleu4'].map((field,idx)=>{
    const color=idx?'var(--clay)':'var(--teal)';
    return `<polyline fill="none" stroke="${color}" stroke-width="2.5" ${idx?'stroke-dasharray="6 3"':''} points="${points.map(row=>`${posX(row.beta)},${posY(row[field],field)}`).join(' ')}"/>${points.map(row=>`<circle cx="${posX(row.beta)}" cy="${posY(row[field],field)}" r="${row.beta===best?5:2.5}" fill="${color}"><title>β=${fixed(row.beta)} · ${metrics[idx]} ${fixed(row[field])}</title></circle>`).join('')}`;
  });
  return `<div class="curve-wrap"><figure><figcaption><b>${names[key]} · Val</b><small>${tr('Selected','选定')} β = ${fixed(best)}</small></figcaption>
  <svg class="chart" role="img" aria-label="${names[key]} ${tr('validation scores','验证分数')}" viewBox="0 0 640 242"><text x="8" y="22" style="fill:var(--teal)">CIDEr-D</text><text x="632" y="22" text-anchor="end" style="fill:var(--clay)">BLEU-4</text>
  ${[0,.5,1].map(ratio=>`<line x1="60" x2="580" y1="${198-144*ratio}" y2="${198-144*ratio}" stroke="var(--line)"/>${['cider','bleu4'].map((field,idx)=>`<text x="${idx?588:52}" text-anchor="${idx?'start':'end'}" y="${202-144*ratio}" font-size="12">${(bounds[field][0]+ratio*(bounds[field][1]-bounds[field][0])).toFixed(1)}</text>`).join('')}`).join('')}
  <path d="M${posX(best)} 42V198" stroke="var(--soft)" stroke-dasharray="3 4"/>${plots.join('')}
  ${points.filter((row,idx)=>idx%2===0).map(row=>`<text x="${posX(row.beta)}" y="219" text-anchor="middle" font-size="12">${fixed(row.beta)}</text>`).join('')}<text x="320" y="240" text-anchor="middle" font-size="12">β</text></svg></figure>
  <p class="note">${tr('Val selects the maximum of CIDEr-D + 2 × BLEU-4','Val 选取 CIDEr-D + 2 × BLEU-4 的最大值')}：${fixed(optimum.objective)}.</p>
  <details><summary>${tr('Validation grid','验证网格')} (11)</summary>${table('Val β',['β','CIDEr-D','BLEU-4',tr('Objective','选参目标')],points.map(row=>[fixed(row.beta),fixed(row.cider),fixed(row.bleu4),fixed(row.objective)]),false)}</details></div>`;
}
export function renderResults({tr,tab,dataset,curves,changeTab,changeDataset}){
  const titles=[tr('Main benchmarks','主表对比'),tr('LEVIR decomposition','LEVIR 逐步拆解'),tr('Validation β curve','验证集 β 曲线')];
  const tabs=byId('result-tabs');
  const previous=tabs.querySelector('[aria-selected=true] .result-cursor');
  const from=previous?.parentElement.id!==`tab-${tab}` && matchMedia('(prefers-reduced-motion:no-preference)').matches ? previous?.getBoundingClientRect() : null;
  tabs.setAttribute('role','tablist');tabs.setAttribute('aria-label',tr('Result views','结果视图'));tabs.setAttribute('focusgroup','tablist nomemory');
  tabs.innerHTML=titles.map((title,idx)=>`<button id="tab-${idx}" role="tab" aria-controls="view-${idx}" aria-selected="${idx===tab}" tabindex="${idx===tab?0:-1}" ${idx===tab?'focusgroupstart':''}>${title}${idx===tab?'<i class="result-cursor" aria-hidden="true"></i>':''}</button>`).join('');
  const cursor=tabs.querySelector('.result-cursor');
  if(from?.width && cursor.animate){
    const to=cursor.getBoundingClientRect();
    if(to.width)cursor.animate([{transform:`translateX(${from.left-to.left}px) scaleX(${from.width/to.width})`},{transform:'none'}],{duration:380,easing:getComputedStyle(cursor).getPropertyValue('--settle').trim()});
  }
  [...tabs.children].forEach((button,idx)=>{button.onclick=()=>changeTab(idx);button.onkeydown=event=>{const dest={ArrowLeft:(idx+2)%3,ArrowRight:(idx+1)%3,Home:0,End:2}[event.key];if(dest!==undefined){event.preventDefault();changeTab(dest)}}});
  const mainRows=Object.entries(main).map(([key,[base,pool,final]])=>{
    const baseline=key==='levir'?ceGreedy:tr('RSCaMa (reported)','RSCaMa（文献报告值）');
    const gain=(metric,label)=>{
      const delta=final[metric]-pool[metric];
      return `<b${delta<0?' class="metric-down"':''}>${label} ${delta<0?'−':'+'}${fixed(Math.abs(delta))}</b>`;
    };
    const rows=[[baseline,'—',base],[scstTop,'—',pool],['Critique-then-Rerank',fixed(betas[key]),final]];
    return `<div class="benchmark-heading"><h3>${names[key]}</h3><span>${tr(`vs. ${scstTop} (same pool)`,`相对 ${scstTop}（同候选池）`)} · ${gain(0,'CIDEr-D')} / ${gain(1,'BLEU-4')}</span></div>${table(names[key],[tr('Method','方法'),'β',...metrics],rows.map(([label,beta,scores])=>[label,beta,...scores.map(fixed)]))}`;
  }).join('');
  const steps=[
    [ceGreedy,138.95,65.55,137,12],['CE Beam-15 Top-1',139.50,67.84,170,4],
    ['SCST (Greedy)',146.34,66.96,91,36],[scstTop,146.35,67.14,92,35],
    ['+ Stage 1',147.93,67.54,105,20],['+ Stage 2 · β = 0',148.72,67.78,105,20],['+ Val β = 0.12',147.65,69.35,105,20]
  ];
  const bodies=[mainRows+`<p class="note">${tr('The labels compare reranking with the first caption from the same SCST pool. The WHU-CDC and DUBAI-CC RSCaMa rows are reported benchmark scores.','增减标签以同一 SCST 候选池的首选为基线。WHU-CDC 和 DUBAI-CC 的 RSCaMa 行为文献报告结果。')}</p>`,
    table('LEVIR-CC',[tr('Configuration','配置'),'CIDEr-D','BLEU-4','FN','FP'],steps.map(([name,cider,bleu,fn,fp])=>[name,fixed(cider),fixed(bleu),fn,fp]))+`<p class="note">${tr('FN: missed changes. FP: false alarms. Both counts stay fixed after Stage 1.','FN 为漏报，FP 为误报。Stage 1 之后两项计数固定。')}</p>`,
    `<div class="dataset">${Object.entries(names).map(([key,name])=>`<button id="ds-${key}" aria-pressed="${key===dataset}">${name}</button>`).join('')}</div>`+(curves?curve(tr,dataset,curves[dataset]):tr('Validation data unavailable.','验证数据暂不可用。'))];
  byId('result-panel').innerHTML=bodies.map((body,idx)=>`<div role="tabpanel" id="view-${idx}" aria-labelledby="tab-${idx}" tabindex="0" ${idx===tab?'':'hidden="until-found"'}><div>${body}</div></div>`).join('');
  Object.keys(names).forEach(key=>byId(`ds-${key}`).onclick=()=>changeDataset(key));
  titles.forEach((title,idx)=>byId(`view-${idx}`).addEventListener('beforematch',()=>changeTab(idx)));
}
