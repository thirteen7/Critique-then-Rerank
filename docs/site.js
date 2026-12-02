import {renderMethod,renderResults} from './panels.js';
import {renderEvidence} from './evidence.js';

const el = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const get = key => {try{return localStorage.getItem(`ctr-${key}`)}catch{return null}};
const store = (key,value) => {try{value ? localStorage.setItem(`ctr-${key}`,value) : localStorage.removeItem(`ctr-${key}`)}catch{}};
const query = new URL(location.href).searchParams.get('lang');
let lang = ['zh','en'].includes(query) ? query : get('lang') === 'zh' ? 'zh' : 'en';
const tr = (en,zh) => lang === 'zh' ? zh : en;
const esc = value => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const media = matchMedia('(prefers-color-scheme: dark)');
const motion = matchMedia('(prefers-reduced-motion: no-preference)');
let override = get('theme'), data, loadFailed = false;
let caseIndex=0, beta=.12, split=50, side=false, cover='B', tab=0, dataset='levir', moduleIndex=2;
let flowRoute='changed';
const staticLabels=all('[data-zh]').map(node=>[node,node.textContent,node.dataset.zh]);
const setPressed=(node,value)=>node.setAttribute('aria-pressed',String(value));
const pressed=value=>`aria-pressed="${value}"`;
function icon(name){return `<i aria-hidden="true" data-icon="${name}" style="--icon:url('assets/icons/${name}.svg')"></i>`}
function theme(){
  const dark = override ? override==='dark' : media.matches;
  document.documentElement.classList.toggle('dark',dark);
  document.querySelector('meta[name="color-scheme"]').content=override || 'light dark';
  el('theme').innerHTML=icon(dark?'sun':'moon');
  el('theme').title=dark?tr('Switch to light theme','切至浅色'):tr('Switch to dark theme','切至暗色');
  el('theme').setAttribute('aria-label',el('theme').title);
}
el('theme').onclick=()=>{
  const target=document.documentElement.classList.contains('dark')?'light':'dark';
  override=target===(media.matches?'dark':'light')?null:target;
  store('theme',override); theme();
};
media.addEventListener('change',theme);
function coverImage(phase){
  cover=phase;
  document.querySelector('.cover').src=`assets/images/cover_${phase}.png`;
  for(const key of ['A','B']){
    const button=el(`cover-${key.toLowerCase()}`);
    button.title=key==='A'?tr('Earlier acquisition','前时相影像'):tr('Later acquisition','后时相影像');
    button.setAttribute('aria-label',button.title); setPressed(button,key===phase); button.onclick=()=>coverImage(key);
  }
}
function motivation(){
  const text=[
    [tr('Better captions already exist in Beam-15','更好的句子已在 Beam-15 候选中'),tr('The generator can describe the right change without ranking that sentence first.','生成器有时已经写对了变化，只是没有把那句话排在第一。')],
    [tr('State detection ≠ detail selection','判断有无变化，不等于选对细节'),tr('Deciding whether anything changed is different from choosing the right object, count or location.','判断场景是否变化，与核对物体类别、数量和位置，是两个不同的问题。')],
    [tr('A state-locked second pass','锁定状态，再做第二次比较'),tr('Stage 1 fixes the state. Stage 2 can refine a changed caption, but it cannot reverse that decision.','第一阶段锁定状态；第二阶段只能在变化描述中精排，不能推翻上一步。')]
  ];
  el('principles').innerHTML=text.map(([title,body],idx)=>`<article><span>0${idx+1} /</span><div><h3>${title}</h3><p>${body}</p></div></article>`).join('');
  const rows=[['Beam-15 Top-1',146.35], [tr('Stage 1 gate','Stage 1 状态门'),147.93],[tr('Same-state oracle','同状态 Oracle'),168.64],[tr('Full-pool oracle','全池 Oracle'),173.13]];
  el('oracle').innerHTML=`<svg class="chart" viewBox="0 0 470 148" role="img" aria-label="${tr('LEVIR-CC oracle headroom','LEVIR-CC 候选池上限')}"><title>${rows.map(row=>row.join(': ')).join('; ')}</title>${rows.map(([name,value],idx)=>`<text x="0" y="${20+idx*32}" font-size="12">${name}</text><rect x="143" y="${9+idx*32}" width="${value*1.45}" height="12" fill="${['var(--soft)','var(--teal)','var(--clay)','var(--line)'][idx]}"/><text x="467" text-anchor="end" y="${20+idx*32}" font-size="14">${value.toFixed(2)}</text>`).join('')}<text x="143" y="145" font-size="11">${tr('+20.71 above the Stage 1 gate','较 Stage 1 高 20.71')}</text></svg>`;
}
const tags=()=>[tr('FP blocked','拦截误报'),tr('Same-state reranking','同状态精排'),tr('Length calibration','长度校准'),tr('Honest boundary','漏报边界')];
function caseTabs(){
  el('case-tabs').innerHTML=data.cases.map((item,idx)=>`<button class="case-tab" ${pressed(caseIndex===idx)} data-case="${idx}"><img loading="lazy" src="${item.image_b}" alt=""><span><small>0${idx+1} / ${item.name.slice(5,11)}</small><strong>${tags()[idx]}</strong></span></button>`).join('');
  for(const button of all('[data-case]')) button.onclick=()=>{
    caseIndex=Number(button.dataset.case); beta=data.cases[caseIndex].default_beta; split=50;
    all('[data-case]').forEach((node,idx)=>setPressed(node,idx===caseIndex)); caseBody();
  };
}
function caseBody(){
  const item=data.cases[caseIndex], changed=item.routed_to_stage2;
  const before=tr('Before','前时相'), after=tr('After','后时相');
  el('case-body').innerHTML=`<figure><div class="paneltop"><b class="tiny">${item.name}</b><div class="switch"><button id="curtain">${tr('Curtain','拉帘')}</button><button id="side">${tr('Side by side','并排')}</button></div></div>
  <div class="compare" style="--split:${split}%"><img class="after" src="${item.image_b}" alt="${item.name} · ${after}"><img class="before" src="${item.image_a}" alt="${item.name} · ${before}"><div class="rail"></div><input id="split" type="range" min="0" max="100" value="${split}" aria-label="${tr('Image comparison divider','时相分界线')}"><small class="lab-a">T₁ · ${before}</small><small class="lab-b">T₂ · ${after}</small></div>
  <figcaption class="note">LEVIR-CC · ${tr('Test split / paired optical imagery','测试集 / 配对光学影像')}</figcaption></figure>
  <div><span class="badge ${item.badge_type==='failure'?'failure':changed?'changed':''}">● ${changed?tr('Changed','有变化'):tr('Unchanged','无变化')}${item.badge_type==='failure'?' / '+tr('False negative','漏报'):''}</span>
  <h3>${esc(item[`title_${lang}`])}</h3><p class="summary">${esc(item[`summary_${lang}`])}</p>
  <div class="stages"><div class="stage-line"><b>Beam-15 Top-1</b><span lang="en">${esc(item.candidates[0].text)}</span></div><div class="stage-line"><b>Stage 1</b><span lang="en">${esc(item.candidates[item.stage1_anchor].text)}</span></div><div class="stage-line"><b>Stage 2 · β</b><span id="final-caption" aria-live="polite"></span></div></div>
  <label class="calibration">β <input id="beta" type="range" min="0" max="0.20" step="0.02" value="${beta}" ${changed?'':'disabled'} aria-label="${tr('Length penalty','长度惩罚')}"><output id="beta-value"></output></label>
  <div class="tiny">${changed?'log(max(p, 10⁻³⁰)) − β · |c|':tr('State locked: Stage 2 is skipped.','状态已锁定，跳过 Stage 2。')}</div>
  ${changed?`<div class="candidate-drawer rank-drawer"><div class="rankhead"><b id="rank-title">${tr('Same-state candidates','同状态候选')}</b><span>${tr('Score','得分')}</span></div><ol class="ranklist" role="list" tabindex="0" aria-labelledby="rank-title">${item.stage2_order.map(index=>`<li class="rank-card" data-index="${index}"><span class="rank-index"><code class="rank-place"></code><small>Beam #${index+1}</small></span><span class="rank-caption" lang="en">${esc(item.candidates[index].text)}</span><span class="rank-score"><code class="rank-value"></code><b>${tr('Selected','选中')}</b></span></li>`).join('')}</ol><div class="candidate-plate"><code class="candidate-plaque">Stage 2 · β</code><span class="candidate-count">${item.stage2_order.length} ${tr('eligible','条候选')}</span><span class="candidate-grip" aria-hidden="true"></span></div></div>`:''}
  <details><summary>${tr('GT captions','GT 描述')} (${item.references.length})</summary><ol lang="en">${item.references.map(text=>`<li>${esc(text)}</li>`).join('')}</ol></details></div>`;
  const comparison=document.querySelector('.compare');
  const setMode=value=>{side=value; comparison.classList.toggle('side',value);setPressed(el('curtain'),!value);setPressed(el('side'),value)};
  setMode(side);el('side').onclick=()=>setMode(true);el('curtain').onclick=()=>setMode(false);
  el('split').oninput=event=>{split=Number(event.target.value);comparison.style.setProperty('--split',`${split}%`)};
  el('beta').oninput=event=>{beta=Number(event.target.value);rank()};rank(false);
}
function rank(allowMotion=true){
  const item=data.cases[caseIndex];
  const ranked=item.routed_to_stage2?item.stage2_order.map(index=>{
    const candidate=item.candidates[index];
    return {candidate,score:Math.log(Math.max(candidate.stage2_prob,1e-30))-beta*candidate.words};
  }).sort((first,second)=>second.score-first.score):[];
  const best=ranked[0]?.candidate ?? item.candidates[item.stage1_anchor];
  el('beta-value').textContent=item.routed_to_stage2?beta.toFixed(2):'—';
  const output=el('final-caption');
  if(output.dataset.index!==String(best.index)){
    output.lang='en';output.textContent=best.text;output.dataset.index=best.index;
  }
  if(!ranked.length)return;
  const list=document.querySelector('.ranklist');
  const rows=[...list.children];
  const byIndex=new Map(rows.map(row=>[Number(row.dataset.index),row]));
  const ordered=ranked.map(({candidate})=>byIndex.get(candidate.index));
  const reordered=ordered.some((row,index)=>row!==rows[index]);
  const animate=reordered&&allowMotion&&motion.matches&&typeof list.animate==='function';
  const before=animate?ordered.map(row=>row.getBoundingClientRect().top):[];
  if(reordered){
    for(const row of rows)row.getAnimations?.().forEach(animation=>animation.cancel());
    ordered.forEach((row,index)=>{
      const next=list.children[index];
      if(next===row)return;
      if(typeof list.moveBefore==='function')list.moveBefore(row,next);
      else list.insertBefore(row,next);
    });
  }
  ordered.forEach((row,index)=>{
    row.querySelector('.rank-place').textContent=String(index+1).padStart(2,'0');
    row.querySelector('.rank-value').textContent=ranked[index].score.toFixed(4);
  });
  if(animate){
    const offsets=ordered.map((row,index)=>before[index]-row.getBoundingClientRect().top);
    ordered.forEach((row,index)=>{
      const offset=offsets[index];
      if(Math.abs(offset)<1)return;
      row.animate([
        {transform:`translateY(${offset}px)`},
        {transform:`translate3d(0,${offset*.24}px,${index===0?12:4}px) rotateX(${offset>0?-5:4}deg)`,offset:.5},
        {transform:'none'}
      ],{duration:250,easing:'cubic-bezier(.22,.72,.23,1)'});
    });
  }
}
function method(){renderMethod(tr,moduleIndex,index=>{moduleIndex=index},flowRoute,route=>{flowRoute=route})}
function results(){renderResults({tr,tab,dataset,curves:data?.val_curves,changeTab:index=>{tab=index;results();el(`tab-${tab}`).focus({preventScroll:true})},changeDataset:key=>{dataset=key;results();el(`ds-${key}`).focus({preventScroll:true})}})}
function render(){
  document.documentElement.lang=tr('en','zh-CN');document.title=`Critique-then-Rerank | ${tr('Remote Sensing Change Captioning','遥感变化描述')}`;
  staticLabels.forEach(([node,en,zh])=>node.textContent=tr(en,zh));setPressed(el('en'),lang==='en');setPressed(el('zh'),lang==='zh');
  document.querySelector('nav').setAttribute('aria-label',tr('Sections','章节导航'));
  theme();coverImage(cover);motivation();method();results();
  if(data){caseTabs();caseBody()}else{el('case-body').textContent=loadFailed?tr('Case data could not be loaded. Reload to retry.','案例数据加载失败，请刷新重试。'):tr('Loading cases…','正在加载案例…')}
}
for(const code of ['en','zh'])el(code).onclick=()=>{lang=code;store('lang',code);const url=new URL(location.href);url.searchParams.set('lang',code);history.replaceState(null,'',url);render();renderEvidence(tr);syncAfterScroll()};
all('.action i').forEach(node=>node.style.setProperty('--icon',`url('assets/icons/${node.dataset.icon}.svg')`));
const links=all('nav a');
const nativeNav=CSS.supports('scroll-target-group: auto')&&CSS.supports('selector(:target-current)');
function markSection(){
  let active=nativeNav?document.querySelector('nav a:target-current'):null;
  if(!active){
    active=links[0];
    for(const link of links)if(document.querySelector(link.hash).getBoundingClientRect().top<=document.querySelector('header').offsetHeight+48) active=link;
    if(window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-3)active=links.at(-1);
  }
  for(const link of links)if(link===active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');
}
const syncAfterScroll=()=>requestAnimationFrame(()=>requestAnimationFrame(markSection));
if(nativeNav&&'onscrollend' in document)document.addEventListener('scrollend',syncAfterScroll);
else window.addEventListener('scroll',markSection,{passive:true});
window.addEventListener('hashchange',syncAfterScroll);
window.addEventListener('resize',syncAfterScroll);render();renderEvidence(tr);syncAfterScroll();
try{const response=await fetch('assets/data/site_data.json');if(!response.ok)throw Error('Data unavailable');data=await response.json()}catch{loadFailed=true}
render();syncAfterScroll();
