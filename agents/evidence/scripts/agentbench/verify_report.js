async page => {
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.reload();
  const title = await page.title();
  if (!title.includes('Liquid')) throw Error('Unexpected report');
  const pages = [];
  const overflow = [];
  for (const width of [320,375,390,640,768,960,1200,1440]) {
    await page.setViewportSize({width,height:960});
    await page.evaluate(() => new Promise(res=>requestAnimationFrame(()=>requestAnimationFrame(res))));
    const info = await page.evaluate(() => ({
      width:document.documentElement.scrollWidth,
      tooWide:[...document.querySelectorAll('h1,h2,header,section,button,select,pre,canvas,table,footer,.pills,.filters')].filter(el=>el.getBoundingClientRect().right>window.innerWidth+1).map(x=>x.id||x.className||x.tagName),
      canvas:[...document.querySelectorAll('canvas')].every(el=>el.width>0&&el.height>0)
    }));
    if(info.width>width || info.tooWide.length || !info.canvas) overflow.push([width,info]);
    pages.push([width,info.width]);
  }
  await page.getByRole('button',{name:'С финальным ответом',exact:true}).click();
  const active=await page.locator('#measure [aria-pressed=true]').innerText();
  if(!active.includes('финальным')) throw Error('Measure did not update');
  await page.locator('#areas button').filter({hasText:'Python'}).first().click();
  await page.locator('#tasks button').filter({hasText:'повторы'}).first().click();
  await page.locator('#dots button').nth(10).click();
  await page.locator('#mode [data-v="bare"]').click();
  if(!await page.locator('#current pre').first().isVisible())throw Error('Code not visible');
  const trace=await page.locator('#current .prompt').innerText();
  const views=await page.locator('#sceneSelect option').count();
  for(let i=0;i<views;i++){
    await page.locator('#sceneSelect').selectOption({index:i});
    for(const v of ['guide','bare']){
      await page.locator('#sceneModes [data-v="'+v+'"]').click();
      const test=await page.evaluate(()=>{
        const e=document.getElementById('angle');
        e.value='32';e.dispatchEvent(new Event('input',{bubbles:true}));
        const canvas=document.getElementById('goalView');
        const data=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
        let n=0;for(let i=3;i<data.length;i+=4)if(data[i]>253)n++;
        return {n,deg:document.getElementById('degrees').innerText};
      });
      if(test.n===0||test.deg!=='32°')errors.push('Invalid scene '+i+v);
    }
  }
  const countMutations=await page.locator('#variant option').count();
  if(countMutations){
    await page.locator('#variantDetails summary').click();
    for(let i=0;i<countMutations;i++){
      await page.locator('#variant').selectOption({index:i});
      const n=await page.locator('#delta tbody tr').count();
      if(n===0)throw Error('No per-task breakdown');
    }
    await page.setViewportSize({width:320,height:820});
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth+1);
    if(overflow)errors.push('Open comparison wider than 320');
    await page.locator('#delta a').first().click();
    const alt=await page.locator('#allRecords .moreCases a').first();
    if(!await alt.count())throw Error('No paired run links');
    await alt.click();
    await page.locator('#variantDetails summary').click();
    await page.setViewportSize({width:1440,height:960});
  }
  const series=await page.locator('#series option').count();
  for(let i=0;i<series;i++){
    await page.locator('#series').selectOption({index:i});
    const n=await page.locator('#type option').count();
    if(n===0)throw Error('Empty series '+i);
    await page.locator('#type').selectOption({index:n-1});
    const m=await page.locator('#sample option').count();
    if(m===0)throw Error('Empty journal '+i);
    await page.locator('#sample').selectOption({index:m-1});
    if(!await page.locator('#allRecords .prompt').innerText())throw Error('Missing prompt '+i);
  }
  const journal=await page.evaluate(()=>{
    const get=k=>document.getElementById(k);
    const choose=(id,v)=>{get(id).value=v;get(id).dispatchEvent(new Event('change',{bubbles:true}))};
    const options=id=>Array.from(get(id).options,o=>o.value);
    const ids=new Set(),labels=[],links=new Set();
    for(const series of options('series')){
      choose('series',series);
      for(const type of options('type')){
        choose('type',type);
        for(const cond of options('cond')){
          choose('cond',cond);
          for(const sample of options('sample')){
            choose('sample',sample);
            const el=get('allRecords');
            const link=el.querySelector('.edge a')?.hash;
            if(!link||!el.querySelector('.prompt')?.textContent||ids.has(link))labels.push([series,type,cond,sample]);
            ids.add(link);
            for(const a of el.querySelectorAll('.moreCases a'))links.add(a.hash);
          }
        }
      }
    }
    for(const a of document.querySelectorAll('a[href^="#run-"]'))links.add(a.hash);
    const bad=[...links].filter(x=>!ids.has(x));
    const visible=parseInt(get('counts').querySelector('b').textContent.replace(/[^0-9]/g,''),10);
    return {n:ids.size,visible,bad:bad.slice(0,5),errors:labels.slice(0,5)};
  });
  if(journal.errors.length||journal.n!==journal.visible||journal.bad.length)throw Error('Inconsistent journal '+JSON.stringify(journal));
  const checkDeep=await page.evaluate(async()=>{
    location.hash='run-conversation-conversation.purchase.000-guide';
    await new Promise(r=>setTimeout(r,120));
    const e=document.getElementById('allRecords');
    return [e.querySelectorAll('.speech').length,e.innerText.includes('Цена лампы'),e.innerText.includes('оператора')];
  });
  if(checkDeep[0]!==2||!checkDeep[1])throw Error('Direct link or dialogue did not load '+checkDeep);
  await page.evaluate(()=>history.replaceState(null,'',location.pathname));
  await page.setViewportSize({width:390,height:844});
  await page.locator('#gallery').scrollIntoViewIfNeeded();
  await page.screenshot({path:'liquid-check-mobile.png'});
  await page.setViewportSize({width:1340,height:900});
  await page.reload();
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:'liquid-check-desktop.png'});
  return {title,pages,overflow,series,views,countMutations,journal,errors,trace:trace.slice(0,55)};
}
