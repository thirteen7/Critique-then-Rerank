import {bindCurtainParticles} from './curtain-particles.js';

const animated=matchMedia('(prefers-reduced-motion: no-preference)');

export function imageCompare(tr,{name,before,after,pixelated=false},state){
  const first=tr('Before','前时相'), second=tr('After','后时相');
  return `<div class="image-compare" data-image-compare>
    <div class="compare-toolbar"><span class="tiny">${tr('Paired imagery','双时相影像')}</span><div class="switch" role="group" aria-label="${tr('Image comparison mode','图像对比模式')}">
      <button type="button" data-view="curtain" aria-pressed="${!state.side}">${tr('Swipe','滑动')}</button><button type="button" data-view="side" aria-pressed="${state.side}">${tr('Side by side','并排')}</button>
    </div></div>
    <div class="compare${state.side?' side':''}${pixelated?' native-tiles':''}" style="--split:${state.position}%">
      <img class="after" loading="lazy" decoding="async" draggable="false" src="${after}" alt="${name} · ${second}">
      <img class="before" loading="lazy" decoding="async" draggable="false" src="${before}" alt="${name} · ${first}">
      <div class="rail" aria-hidden="true"><i></i><b><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="m8 8-4 4 4 4m8-8 4 4-4 4m-4-9v10"/></svg></b></div>
      <input type="range" min="0" max="100" step="1" value="${state.position}" aria-label="${tr('Image comparison divider','时相分界线')}" ${state.side?'disabled':''}>
      <small class="lab-a">T₁ <span>${first}</span></small><small class="lab-b">T₂ <span>${second}</span></small>
    </div></div>`;
}

export function bindImageCompare(container,tr,state){
  const viewer=container.querySelector('[data-image-compare]');
  const comparison=viewer.querySelector('.compare'), input=comparison.querySelector('input');
  const buttons=[...viewer.querySelectorAll('[data-view]')];
  const update=()=>{
    state.position=input.valueAsNumber;
    comparison.style.setProperty('--split',`${state.position}%`);
    input.setAttribute('aria-valuetext',tr(`${state.position}% Before, ${100-state.position}% After`,`前时相 ${state.position}%，后时相 ${100-state.position}%`));
  };
  input.addEventListener('input',update);
  const stopParticles=bindCurtainParticles(input,comparison.querySelector('.rail'),container);
  update();
  for(const button of buttons)button.onclick=()=>{
    state.side=button.dataset.view==='side';
    comparison.classList.toggle('side',state.side);
    input.disabled=state.side;
    if(state.side)stopParticles();
    for(const option of buttons)option.setAttribute('aria-pressed',String(option===button));
  };
}

export function mountCaseTabs(list,panel,labels,active,onChange){
  list.innerHTML=labels.map((label,index)=>`<button type="button" id="${list.id}-${index}" role="tab" data-case-tab="${index}" aria-selected="false" tabindex="-1"><span class="case-number" aria-hidden="true">${String(index+1).padStart(2,'0')}</span><span class="case-tab-text">${label}</span></button>`).join('');
  const tabs=[...list.children];
  const highlight=document.createElement('span');
  highlight.className='qualitative-highlight';
  highlight.setAttribute('aria-hidden','true');
  const reveal=tab=>{
    const viewport=list.getBoundingClientRect(), bounds=tab.getBoundingClientRect();
    if(bounds.left<viewport.left+4)list.scrollLeft+=bounds.left-viewport.left-4;
    else if(bounds.right>viewport.right-4)list.scrollLeft+=bounds.right-viewport.right+4;
  };
  const select=(index,animate=false)=>{
    const previous=highlight.parentElement;
    highlight.getAnimations?.().forEach(animation=>animation.cancel());
    for(const [position,tab] of tabs.entries()){
      tab.setAttribute('aria-selected',String(position===index));
      tab.tabIndex=position===index?0:-1;
    }
    const tab=tabs[index];
    tab.prepend(highlight);
    panel.setAttribute('aria-labelledby',tab.id);
    reveal(tab);
    if(animate&&animated.matches&&previous&&typeof highlight.animate==='function'){
      const start=previous.getBoundingClientRect(), end=tab.getBoundingClientRect();
      if(Math.abs(start.left-end.left)<list.clientWidth){
        highlight.animate([{transform:`translateX(${start.left-end.left}px) scaleX(${start.width/end.width})`},{transform:'none'}],{duration:360,easing:'cubic-bezier(.22,.72,.23,1)'});
      }
    }
  };
  const activate=index=>{
    if(index===active)return;
    active=index;
    select(index,true);
    onChange(index);
  };
  for(const [index,tab] of tabs.entries()){
    tab.onclick=()=>activate(index);
    tab.onfocus=()=>activate(index);
    tab.onkeydown=event=>{
      const next={ArrowLeft:(index+tabs.length-1)%tabs.length,ArrowRight:(index+1)%tabs.length,Home:0,End:tabs.length-1}[event.key];
      if(next===undefined)return;
      event.preventDefault();
      tabs[next].focus({preventScroll:true});
    };
  }
  select(active);
}
