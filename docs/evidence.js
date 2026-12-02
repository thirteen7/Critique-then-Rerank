import {imageCompare,bindImageCompare,mountCaseTabs} from './qualitative.js';

const tasks = [
  {
    label:['Change state','变化状态'], input:['Images only','仅输入影像'],
    role:['Stage 1 warm-start probe','Stage 1 预热探针'], pair:'000033',
    question:['Did the scene physically change?','场景本身发生变化了吗？'],
    summary:['The model sees both dates without any caption. It chooses No change despite the shift in lighting.','模型只看两期影像，不输入描述；光照有变化，但模型判断场景无变化。'],
    result:['No change','无变化']
  },
  {
    label:['Caption verification','描述核验'], input:['Swap the image pair','替换整组影像'],
    role:['Stage 2 factuality probe','Stage 2 事实核验探针'], pair:'000325',
    question:['Do both dates support the fixed caption?','两期影像支持这句固定描述吗？'],
    summary:['Keep the caption fixed. Replace both images with a different scene to see the recorded decision flip.','固定描述，只替换整组双时相影像，观察记录中的判断如何翻转。']
  },
  {
    label:['Pairwise preference','成对偏好'], input:['Reverse caption order','交换描述顺序'],
    role:['Stage 1 preference probe','Stage 1 偏好探针'], pair:'000109',
    question:['Which caption fits the two dates?','哪一句更符合两期影像？'],
    summary:['Keep the images fixed. The house-construction caption wins whether it is option A or option B.','保持影像不变。「建了房屋」这句无论放在 A 还是 B，都被选中。']
  },
  {
    label:['Listwise selection','列表选句'], input:['Full pool → change subset','完整池 → 有变化子集'],
    role:['Actual inference','实际推理'], pair:'000699',
    question:['Which change caption is best supported?','哪句变化描述最符合影像？'],
    summary:['Stage 1 locks Changed with beam #1. Stage 2 uses the changed subset and β = 0.12 to choose beam #2, specifying “along the road.”','Stage 1 用第 1 个候选锁定「有变化」；Stage 2 在有变化子集中以 β = 0.12 精排，选出明确写出「沿路」的第 2 个候选。']
  }
];

const comparisons = [
  {
    pair:'001227', label:['Multiple objects','多类目标'],
    insight:['The two-stage output mentions both buildings and parking, and corrects Flat’s singular building count.','两阶段输出同时写出建筑和停车场，并纠正 Flat 把多栋建筑写成一栋的问题。'],
    rows:[
      ['some buildings and parking lots are constructed beside the road on the bareland'],
      ['some buildings are built'],
      ['a parking lot is built on the bareland'],
      ['a building with a parking lot is built on the bareland',['a parking lot'],['a building']],
      ['some buildings with a parking lot are built on the bareland',['some buildings','a parking lot']]
    ]
  },
  {
    pair:'001325', label:['Spatial layout','空间布局'],
    insight:['The final caption describes two rows on opposite sides of the road, rather than placing them simply on bare land.','最终描述交代了道路两侧各有一排房屋，比只说建在空地上更具体。'],
    rows:[
      ['many houses show up on both sides along the road'],
      ['some houses are built along the road'],
      ['two rows of houses are built on the bareland',[],['on the bareland']],
      ['many houses are built on the bareland',[],['on the bareland']],
      ['two rows of houses are built on both sides of the road',['two rows of houses','both sides of the road']]
    ]
  },
  {
    pair:'001280', label:['Location','目标位置'],
    insight:['The final caption keeps the large building and locates it at the top of the image.','最终描述保留了大型建筑这一目标，并指出它位于画面上方。'],
    rows:[
      ['a large building shows up on the top side of the scene and two small tracks appear'],
      ['a large building appears on the top side of the scene'],
      ['a large building with a parking lot is built on the bareland',[],['on the bareland']],
      ['some buildings with a parking lot is built on the bareland',[],['some buildings','on the bareland']],
      ['a large building with a parking lot is built at the top',['a large building','at the top']]
    ]
  },
  {
    pair:'000296', label:['No-change gate','无变化门控'],
    insight:['CE and Two-stage agree with the GT caption. The state gate rejects the construction false alarm from SCST top-1 and Flat.','CE 与两阶段方法都与 GT 描述一致。状态门拦截了 SCST 首选和 Flat 对新建房屋的误报。'],
    rows:[
      ['the scene is the same as before'],
      ['the scene is the same as before',['same as before']],
      ['some houses are built at the top of the scene',[],['some houses are built']],
      ['some houses are built at the top of the scene',[],['some houses are built']],
      ['the scene is the same as before',['the scene is the same as before']]
    ]
  }
];

const fixedCaption='houses are built along the road and some brushwoods disappear';
const preferenceCaptions=['houses are built in an open space','no change has occurred'];
const listwiseCaptions=[
  'a row of houses is built on the right side of the scene',
  'a row of houses is built along the road',
  'a row of houses is built on both sides of the road'
];

let taskIndex=0, modelIndex=0, imageSwap=false, orderSwap=false;
const decisionView={position:50,side:false}, modelView={position:50,side:false};
const el=id=>document.getElementById(id);

function pairedImages(tr,pair,state,description=''){
  const name=`test_${pair}`;
  const viewer=imageCompare(tr,{name,before:`assets/images/${name}_A.webp`,after:`assets/images/${name}_B.webp`},state);
  return `<figure class="evidence-media">${viewer}<figcaption><code>LEVIR-CC · ${name}</code>${description?`<span>${description}</span>`:''}</figcaption></figure>`;
}

function choices(buttons,index,control){
  return buttons.map(([label,hint],idx)=>`<button type="button" aria-pressed="${idx===index}" aria-controls="${control}"><span class="evidence-index">0${idx+1}</span><span><strong>${label}</strong>${hint?`<small>${hint}</small>`:''}</span></button>`).join('');
}

function evidenceDrawer(content,plate,label,enter){
  return `<div class="candidate-drawer evidence-drawer"${enter?' data-enter':''}>${content}<div class="candidate-plate"><span class="candidate-plaque">${plate}</span><span class="candidate-count">${label}</span><span class="candidate-grip" aria-hidden="true"></span></div></div>`;
}

function decision(tr,announce=false){
  const task=tasks[taskIndex];
  const selected=tr('Selected','选中');
  let pair=task.pair, description='', result='', controls='', cards='', note='';
  if(taskIndex===0){
    result=tr(...task.result);
    cards=`<ul class="evidence-recess evidence-options" role="list"><li class="evidence-card"><span>${tr('Change','有变化')}</span></li><li class="evidence-card picked"><span>${result}</span><b>${selected} · 0.924</b></li></ul>`;
    note=`<p class="tiny">${tr('P(No change) = 0.924','P(无变化) = 0.924')}</p>`;
  }else if(taskIndex===1){
    const supports=!imageSwap;
    pair=supports?task.pair:'000400';
    description=supports?tr('Supporting pair','支持描述的影像'):tr('Conflicting pair','与描述冲突的影像');
    result=`${supports?tr('Yes','是'):tr('No','否')} · P(Yes) ${supports?'&gt; 0.999':'&lt; 0.001'}`;
    controls=`<blockquote lang="en" class="fixed-caption">${fixedCaption}</blockquote><div class="evidence-switch" role="group" aria-label="${tr('Image pair for the fixed caption','固定描述对应的影像对')}"><button type="button" data-swap="image-a" aria-pressed="${supports}">${tr('Supporting images','支持影像')}</button><button type="button" data-swap="image-b" aria-pressed="${!supports}">${tr('Conflicting images','冲突影像')}</button></div>`;
    cards=`<div class="evidence-recess"><p class="evidence-card picked evidence-verdict${supports?'':' conflicting'}" data-verdict>${result}</p></div>`;
  }else if(taskIndex===2){
    const confidence=orderSwap?'0.915':'0.969';
    result=`${selected} ${orderSwap?'B':'A'} · ${confidence}`;
    controls=`<div class="evidence-switch" role="group" aria-label="${tr('Caption option order','候选句顺序')}"><button type="button" data-swap="order-a" aria-pressed="${!orderSwap}">${tr('Original A / B','原顺序 A / B')}</button><button type="button" data-swap="order-b" aria-pressed="${orderSwap}">${tr('Reversed B / A','交换 A / B')}</button></div>`;
    cards=`<ol class="evidence-recess evidence-options" role="list">${(orderSwap?[1,0]:[0,1]).map((index,position)=>`<li class="evidence-card${index===0?' picked':''}"><code>${position?'B':'A'}</code><span lang="en">${preferenceCaptions[index]}</span>${index===0?`<b>${selected} · ${confidence}</b>`:''}</li>`).join('')}</ol>`;
  }else{
    result=tr('Stage 1 selects #1; Stage 2 returns #2.','Stage 1 选择第 1 个候选；Stage 2 输出第 2 个候选。');
    cards=`<ol class="evidence-recess evidence-options" role="list">${listwiseCaptions.map((caption,idx)=>`<li class="evidence-card${idx===1?' picked':''}"><code>#${[1,2,4][idx]}</code><span lang="en">${caption}</span>${idx===0?`<b>${tr('Stage 1 · Changed','Stage 1 · 有变化')}</b>`:idx===1?`<b>${tr('Stage 2 · Final','Stage 2 · 输出')}</b>`:''}</li>`).join('')}</ol>`;
  }
  const drawer=evidenceDrawer(cards,tr('Decision trace','决策过程'),taskIndex===3?tr('3 of 15 candidates shown','展示 15 个候选中的 3 个'):tr('Recorded decision','原始决策记录'),announce);
  const panel=el('decision-panel');
  panel.innerHTML=`<div class="evidence-spread">${pairedImages(tr,pair,decisionView,description)}<div class="evidence-response"><span class="evidence-chip ${taskIndex===3?'live-path':''}">${tr(...task.role)}</span><h3>${tr(...task.question)}</h3><p>${tr(...task.summary)}</p>${controls}${drawer}${note}</div></div>`;
  bindImageCompare(panel,tr,decisionView);
  if(announce)el('evidence-announcement').textContent=`${tr(...task.label)}: ${el('decision-panel').querySelector('[data-verdict]')?.textContent ?? result}`;
}

function markedCaption([caption,grounded=[],issues=[]]){
  const marks=[...grounded.map(text=>[text,'grounded']),...issues.map(text=>[text,'imprecise'])];
  return marks.reduce((text,[part,kind])=>text.replace(part,`<span class="${kind}">${part}</span>`),caption);
}

function comparison(tr,enter=false){
  const item=comparisons[modelIndex];
  const labels=['GT','CE Beam-15 Top-1','SCST Beam-15 Top-1',tr('Flat reranker','Flat 单阶段重排'),tr('Two-stage','两阶段重排')];
  const ledger=`<dl class="evidence-recess caption-ledger">${item.rows.map((row,idx)=>`<div class="evidence-card${idx===4?' picked':''}"><dt>${labels[idx]}</dt><dd lang="en">${markedCaption(row)}</dd></div>`).join('')}</dl>`;
  const drawer=evidenceDrawer(ledger,tr('Caption comparison','描述对照'),tr('5 recorded captions','5 条原始描述'));
  const panel=el('model-panel');
  panel.toggleAttribute('data-case-enter',enter);
  panel.innerHTML=`<div class="evidence-spread">${pairedImages(tr,item.pair,modelView)}<div class="evidence-response"><div class="output-heading"><h3>${tr('Recorded captions','论文原始描述')}</h3><span class="tiny">LEVIR-CC</span></div>${drawer}<p class="evidence-insight">${tr(...item.insight)}</p></div></div>`;
  bindImageCompare(panel,tr,modelView);
}

export function renderEvidence(tr){
  const decisionTabs=el('decision-tabs'), modelTabs=el('model-tabs');
  decisionTabs.innerHTML=choices(tasks.map(item=>[tr(...item.label),tr(...item.input)]),taskIndex,'decision-panel');
  [...decisionTabs.children].forEach((button,index)=>button.onclick=()=>{
    if(index===taskIndex)return;
    taskIndex=index;
    decisionView.position=50;
    for(const choice of decisionTabs.children)choice.setAttribute('aria-pressed',String(choice===button));
    decision(tr,true);
  });
  mountCaseTabs(modelTabs,el('model-panel'),comparisons.map(item=>`<strong>${tr(...item.label)}</strong><small>test_${item.pair}</small>`),modelIndex,index=>{
    modelIndex=index;
    modelView.position=50;
    comparison(tr,true);
    el('evidence-announcement').textContent=`${tr(...comparisons[index].label)} · test_${comparisons[index].pair}`;
  });
  el('decision-panel').onclick=event=>{
    const button=event.target.closest('button[data-swap]');
    if(!button || button.getAttribute('aria-pressed')==='true')return;
    const value=button.dataset.swap;
    if(taskIndex===1)imageSwap=value==='image-b';
    if(taskIndex===2)orderSwap=value==='order-b';
    decision(tr,true);
    el('decision-panel').querySelector(`button[data-swap="${value}"]`).focus({preventScroll:true});
  };
  decision(tr);
  comparison(tr);
}
