const motion=matchMedia('(prefers-reduced-motion: no-preference)');
const source=new URL('./assets/vendor/tsparticles-3.9.1/tsparticles.basic.bundle.min.js',import.meta.url);
let bundledEngine, activeDrag;

function loadEngine(){
  return bundledEngine??=new Promise(resolve=>{
    const script=document.createElement('script');
    script.src=source.href;
    script.onload=()=>resolve(typeof window.loadBasic==='function'?window.loadBasic(window.tsParticles).then(()=>window.tsParticles).catch(()=>null):null);
    script.onerror=()=>resolve(null);
    document.head.append(script);
  });
}

const options={
  fullScreen:{enable:false},
  fpsLimit:36,
  detectRetina:true,
  particles:{
    number:{value:32},
    color:{value:['#e6fff5','#a3ffe0','#70e6d1']},
    opacity:{value:{min:.28,max:.92}},
    size:{value:{min:.6,max:1.7}},
    move:{enable:true,direction:'right',speed:{min:.5,max:1.5},outModes:{default:'out'}}
  }
};

export function bindCurtainParticles(input,rail,container){
  let drag;
  const stop=()=>{
    if(!drag)return;
    drag.listeners.abort();
    drag.observer.disconnect();
    drag.particles?.destroy();
    drag.layer?.remove();
    drag=null;
    if(activeDrag===stop)activeDrag=null;
  };
  input.addEventListener('pointerdown',event=>{
    if(!event.isPrimary||event.button!==0||input.disabled||!motion.matches)return;
    activeDrag?.();
    const listeners=new AbortController();
    const observer=new MutationObserver(()=>{if(!input.isConnected)stop()});
    drag={pointer:event.pointerId,listeners,observer};
    activeDrag=stop;
    observer.observe(container,{childList:true,subtree:true});
    const end=event=>{if(event.pointerId===drag?.pointer)stop()};
    const settings={capture:true,signal:listeners.signal};
    window.addEventListener('pointerup',end,settings);
    window.addEventListener('pointercancel',end,settings);
    window.addEventListener('blur',stop,{signal:listeners.signal});
    document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()},settings);
    motion.addEventListener('change',stop,settings);
    loadEngine();
  });
  input.addEventListener('input',async()=>{
    const current=drag;
    if(!current||current.mounted)return;
    current.mounted=true;
    const engine=await loadEngine();
    if(!engine||current!==drag||!input.isConnected||input.disabled)return;
    const layer=document.createElement('span');
    layer.className='curtain-particles';
    rail.prepend(layer);
    current.layer=layer;
    try{
      const particles=await engine.load({element:layer,options});
      if(current===drag)current.particles=particles;
      else particles?.destroy();
    }catch{
      if(current===drag)stop();
    }
  });
  return stop;
}
