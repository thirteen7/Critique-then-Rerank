export function mountRouteStory(root,tr,initialChapter){
  const chapters=[tr('Generate candidates','生成候选'),tr('Lock the state','锁定状态'),tr('Return a caption','输出描述')];
  root.innerHTML=`<div class="story-copy"><span class="flow-micro"><i></i>${tr('Guided replay','推理分镜')}</span><h3>${tr('Follow one caption decision','跟看一次选句')}</h3>
    <div class="story-chapters" role="group" aria-label="${tr('Inference chapters','推理分镜章节')}">${chapters.map((label,index)=>`<button type="button" data-chapter="${index}" aria-controls="story-readout"><small>0${index+1}</small>${label}</button>`).join('')}</div></div>
    <div class="story-instrument"><div class="story-viewport" aria-hidden="true"><div class="story-camera"><div class="story-plane">
    <svg viewBox="0 0 100 100" preserveAspectRatio="none"><path class="story-input-wire" d="M18 50H47"/><path class="story-exit-wire" d="M47 50H62Q64 50 64 46V29Q64 25 66 25H82"/><path class="story-rank-wire" d="M47 50H62Q64 50 64 54V71Q64 75 66 75H82"/></svg>
    <div class="story-node pool"><small>01 / SCST</small><b>Beam-15</b></div><div class="story-node gate"><small>02 / GATE</small><b>Stage 1</b></div><div class="story-node exit"><small>A / ${tr('EXIT','直出')}</small><b>${tr('Unchanged','无变化')}</b></div><div class="story-node rank"><small>B / ${tr('RERANK','精排')}</small><b>Stage 2</b></div>
    </div></div></div><div class="story-readout" id="story-readout" role="status" aria-atomic="true"></div></div>`;
  const buttons=[...root.querySelectorAll('[data-chapter]')];
  const readout=root.querySelector('.story-readout');
  let chapter=initialChapter, route, item;
  function paint(){
    const changed=route==='changed';
    const isTop=chapter===0||(chapter===1&&item.anchor===1);
    const notes=[tr('The generator ranks this caption first.','生成器将这条候选排在首位。'),changed?tr('Stage 1 anchors on a change caption. Only change captions remain eligible.','Stage 1 选中变化描述，此后只能从变化候选中选句。'):tr('Stage 1 rejects the construction claim and locks No change.','Stage 1 排除新建建筑的误报，锁定无变化。'),changed?tr('Stage 2 selects a more specific caption from the same state.','Stage 2 从同状态候选中选出更具体的描述。'):tr('The anchor is returned verbatim. Stage 2 does not run.','直接输出锚定原句，不执行 Stage 2。')];
    root.dataset.chapter=String(chapter);root.dataset.route=route;
    buttons.forEach((button,index)=>button.setAttribute('aria-pressed',String(index===chapter)));
    readout.innerHTML=`<div class="story-meta"><span>LEVIR-CC / test_${item.pair}</span><span>0${chapter+1} / 03</span></div><p>${notes[chapter]}</p><blockquote lang="en"><b>#${isTop?1:item.beam}</b> ${isTop?item.top:item.other}</blockquote>`;
  }
  buttons.forEach((button,index)=>button.onclick=()=>{if(index!==chapter){chapter=index;paint()}});
  return (nextRoute,example)=>{route=nextRoute;item=example;paint()};
}
