import {fields,reportScore,parseReport,retrieve,inferPatch,knowledge} from './core.mjs'
const $=id=>document.getElementById(id),app=$('app'),dialog=$('modal')
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';')
const paths={
home:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
symptoms:'M9 5H6q-2 0-2 2v13q0 2 2 2h12q2 0 2-2V7q0-2-2-2h-3 M9 3h6v4H9z M7 14h3l2-4 2 7 1-3h2',
images:'M4 8V4h4 M16 4h4v4 M20 16v4h-4 M8 20H4v-4 M3 12h18 M8 9q4-7 8 0 M8 15q4 7 8 0',
report:'M5 2h9l5 5v15H5z M14 2v6h5 M9 17v-4 M12 17v-7 M15 17v-2',
assistant:'M10 4q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9Z M18 2q.5 4 4 4-3.5.5-4 4-.5-3.5-4-4 3.5 0 4-4Z',
models:'M12 6Q7 2 2 4v15q5-2 10 2 5-4 10-2V4q-5-2-10 2v15',
lock:'M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3',
plus:'M12 5v14M5 12h14', upload:'M12 16V3 M7 8l5-5 5 5 M4 14v6h16v-6',print:'M6 8V3h12v5 M6 17H3V9h18v8h-3 M6 14h12v7H6z',heart:'M20.5 5c-2.8-2.9-6-2-8.5.5C9.5 3 6.3 2.1 3.5 5 0 8.7 4 14 12 21c8-7 12-12.3 8.5-16Z'
}
const ico=k=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[k]+'"/></svg>'
const pages={home:'Overview',symptoms:'Symptoms',images:'Mammograms',report:'Report lab',assistant:'Assistant',models:'Model notes'}
const button=(s,id,c='',i='')=>'<button type="button" class="'+c+'" id="'+id+'">'+(i?ico(i):'')+s+'</button>'
const a=(url,title)=>'<a target="_blank" rel="noopener noreferrer" href="'+url+'">'+title+'</a>'
const go=(page,title,c='primary')=>'<a class="btn '+c+'" href="#'+page+'">'+title+'</a>'
const on=(id,fn)=>{if($(id))$(id).onclick=fn}
let timer
function notice(s){$('notice').textContent=s;clearTimeout(timer);timer=setTimeout(()=>$('notice').textContent='',4400)}
const pct=p=>(p*100).toFixed(1)+'%'
let state,report,patch,page,generator,loading=false,version=0
const example='Age: 54\nMass shape: Oval\nMargin: Circumscribed\nMass density: Iso'
function reset(sample=false){
  version++
  generator?.dispose();generator=null
  for(const v of Object.values(state?.images||{}))URL.revokeObjectURL(v)
  state={sample,history:sample?{Age:'54',Side:'Left',Duration:'1–4 weeks',Growth:'Unsure','Family history':'Unknown',Symptoms:['New lump']}:null,images:{},text:sample?example:'',form:sample?parseReport(example):{},score:null,messages:[],language:'en',llm:false}
  if(sample&&report)state.score=reportScore(report,state.form)
}
reset()
function title(t,desc){return '<div class="title split"><div><h1>'+t+'</h1><p>'+desc+'</p></div>'+button('Case summary','summary','','print')+'</div>'}
function show(content){dialog.innerHTML=content;dialog.showModal();on('close',()=>dialog.close())}
function summary(){
 const d=state, lines=['PINK RIBBON   /   Educational case notes',d.sample?'Started from a fictional sample. May contain edits.':'Session notes • Unverified inputs','', 'SYMPTOM HISTORY']
 if(d.history)for(const [k,v] of Object.entries(d.history))lines.push(k+' — '+(Array.isArray(v)?v.join(', '):v||'Not given'))
 else lines.push('No history saved.')
 lines.push('','MAMMOGRAPHY VIEWS',Object.keys(d.images).join(', ')||'None reviewed.','Images are for visual review only.','', 'REPORT LAB')
 if(d.score)lines.push('Age '+d.form.age,...Object.keys(fields).map(k=>'Mass '+k+' — '+fields[k][+d.form[k]-1]),'UCI research model output — '+pct(d.score.p)+' (malignant class).','This is an uncalibrated dataset score, not personal cancer risk.')
 else lines.push('No reviewed result.')
 lines.push('','QUESTIONS FOR A CLINICIAN','• What follow-up does the finding need, and when?','• Do prior scans or family history change the plan?','','New or unusual breast changes deserve prompt medical review.','This educational summary cannot diagnose or rule out cancer.','Reference — https://www.cancer.gov/types/breast/symptoms')
 show('<h2>Case summary</h2><pre>'+escape(lines.join('\n'))+'</pre><div class="btns">'+button('Print or save PDF','print','primary','print')+button('Close','close')+'</div>')
 on('print',()=>window.print())
}
function confirmReset(sample){
 if(!(state.history||state.text||Object.values(state.form).some(Boolean)||Object.keys(state.images).length||state.messages.length||state.crop)){reset(sample);render();return}
 show('<h2>Replace this case?</h2><p class="tip">Current notes, images, results and chat will be cleared from this tab.</p><div class="btns">'+button(sample?'Load sample':'Clear case','ok','primary')+button('Cancel','close')+'</div>')
 on('ok',()=>{dialog.close();reset(sample);render()})
}
function home(){
 const count=Object.keys(state.images).length
 const cards=[
 ['symptoms','','Symptom history','Record changes, timing and personal history for a clinician.','Review symptoms',state.history?'Saved':'Not started'],
 ['images','violet','Mammogram viewer','Compare CC and MLO views and explore the lesion crop CNN.','Open viewer',count?count+' of 4 views':state.crop?'Crop loaded':'No views'],
 ['report','aqua','Report analysis','Import a report and explore how each finding affects the model.','Open report lab',state.score?'Analyzed':state.text?'Draft':'No report']]
 app.innerHTML='<section class="hero"><div class="art"><div class="orbit"></div><div class="orbit two"></div><div class="orbit three"></div><span class="star">✦</span><span class="star end">✦</span><img src="ribbon.svg" alt=""></div><div class="tag">'+ico('heart')+' Breast health workspace</div><h1>'+(state.sample?'Sample case review':'Your case overview')+'</h1><p>'+(state.sample?'Explore a fictional case with a new lump and a mammography report. No real patient images are included.':'Bring symptoms, mammograms and report findings together in one private, educational workspace.')+'</p><div class="btns">'+(state.sample?go('report','Review sample report'):go('symptoms',ico('plus')+' Start a case'))+button(state.sample?'Clear sample':'Load sample case','sample')+'</div></section>'+
 '<div class="section"><h2>Case workspace</h2><div class="row">'+button('Case summary','summary','flat','print')+(!state.sample?button('Reset','reset','flat'):'')+'</div></div><div class="grid">'+cards.map(([k,c,t,desc,link,status])=>'<a class="card" href="#'+k+'"><div class="split"><div class="icon '+c+'">'+ico(k)+'</div><span class="badge '+(!/^(No |Not )/.test(status)?'yes':'')+'">'+status+'</span></div><h3>'+t+'</h3><p>'+desc+'</p><span class="link">'+link+'</span></a>').join('')+'</div><div class="strip"><div class="icon">'+ico('assistant')+'</div><div><h3>Ask Ribbon</h3><p>Explore breast health terms with sources in English or Hinglish.</p></div>'+go('assistant','Open assistant','')+'</div><div class="row soft" style="margin-top:20px">'+ico('lock')+' Case data stays in this tab and clears on refresh. Use de-identified examples only.</div>'
 on('sample',()=>confirmReset(!state.sample));on('reset',()=>confirmReset(false))
}
function select(k,label,choices,v,number=false){
 return '<label class="field">'+label+'<select name="'+k+'" id="'+k+'"><option value="">Select</option>'+choices.map((s,i)=>{const val=number?String(i+1):s;return '<option '+(String(v)===val?'selected':'')+' value="'+val+'">'+s+'</option>'}).join('')+'</select></label>'
}
function symptoms(){
 const h=state.history||{},yes=['Yes','No','Unknown']
 const choices=['New lump','Persistent pain','Nipple discharge','Nipple turning inward','Skin dimpling or redness','Underarm swelling','Shape or size change','No changes noticed']
 const groups={Side:['Left','Right','Both','Unsure'],Duration:['Under a week','1–4 weeks','Over a month','Unsure'],Growth:['Increasing','Unchanged','Decreasing','Unsure'],'Family history':yes,'Previous breast cancer':yes,'Prior biopsy':yes,Menopause:['Pre','Peri','Post','Unknown','Not applicable'],'Hormonal therapy':yes,'BRCA status':['Unknown','Negative','BRCA1 positive','BRCA2 positive']}
 app.innerHTML=title('Symptom history','Prepare a concise note for your appointment.')+'<div class="columns"><form id="intake" class="panel"><h2>What have you noticed?</h2><p>Select all that apply.</p><div class="chips">'+choices.map(s=>'<label class="chip"><input type="checkbox" name="Symptoms" value="'+s+'" '+(h.Symptoms?.includes(s)?'checked':'')+'>'+s+'</label>').join('')+'</div><div class="formgrid"><label class="field">Age (years)<input name="Age" type="number" min="1" max="120" value="'+escape(h.Age)+'"></label>'+Object.entries(groups).map(([k,v])=>select(k,k==='Growth'?'Lump size change':k,v,h[k])).join('')+'</div><div class="btns"><button class="primary">Save history</button>'+go('home','Overview','')+'</div></form><div class="panel"><h2>Visit preparation</h2><div id="next"></div><hr class="sep"><p>These notes stay separate from the report model. Symptoms alone cannot determine whether a lump is benign or malignant.</p><p>'+a(knowledge[0].href,knowledge[0].title)+'</p></div></div>'
 const form=$('intake'),checks=[...form.querySelectorAll('input[type=checkbox]')]
 function update(e){
   if(e?.target.type==='checkbox'&&e.target.checked)for(const box of checks)if((box===checks.at(-1))!==(e.target===checks.at(-1)))box.checked=false
   const symptoms=checks.filter(c=>c.checked&&c!==checks.at(-1)).map(c=>c.value)
   $('next').innerHTML='<div class="tip '+(symptoms.length?'warn':'')+'">'+(symptoms.length?'Contact a healthcare professional promptly about new or persistent changes. Don’t wait for an app score.':'Mention any unusual breast changes to a healthcare professional. No symptoms does not rule out cancer.')+'</div><p>'+escape(symptoms.join(' · '))+'</p><p>Note when changes started, whether they affect one side, and what has changed since your last visit.</p>'
 }
 form.onchange=update;update()
 form.onsubmit=e=>{
   e.preventDefault()
   const f=new FormData(form), list=f.getAll('Symptoms')
   if(!list.length)return notice('Choose a symptom or select “No changes noticed”.')
   state.history={...Object.fromEntries(f),Symptoms:list};notice('History saved for this session');summary()
 }
}
function result(){
 const r=state.score
 if(!r)return '<h2>Model output</h2><p>Review the four fields before running logistic regression. Missing values are never guessed.</p><div class="tip">Use the density of the specific mass. Overall breast density (A–D) cannot be substituted.</div>'
 return '<span class="tag">Research score</span><div class="number">'+pct(r.p)+'</div><b>Malignant-class model output</b><p>This is a model response for a described mass, not your personal cancer risk. It cannot confirm or rule out cancer.</p><hr class="sep"><h3>What moved the score?</h3><p class="fine">Log-odds contributions relative to the fitted intercept. Pink adds, teal subtracts.</p>'+Object.entries(r.parts).map(([k,v])=>'<div class="barrow"><span>'+k+'</span><div class="track"><span class="'+(v<0?'neg':'')+'" style="width:'+Math.min(50,Math.abs(v)*20)+'%;'+(v<0?'right':'left')+':50%"></span></div><b>'+(v>0?'+':'')+v.toFixed(2)+'</b></div>').join('')+'<small>Intercept '+report.intercept.toFixed(2)+' · Exact logistic decomposition</small><p>'+go('models','View evaluation','flat')+'</p>'
}
function reportLab(){
 const f=state.form
 app.innerHTML=title('Report lab','Explore a radiologist-described mass with a trained logistic regression model.')+'<div class="columns"><div class="panel"><div class="split"><h2>Report text</h2>'+button('Use example','example','flat')+'</div><p>Use an anonymized example. Check every extracted value.</p><div class="btns"><label class="btn" for="document">'+ico('upload')+' Import file</label><input hidden id="document" type="file" accept=".txt,.png,.jpg,.jpeg,.pdf"><small>TXT, PDF, JPG or PNG · 10 MB</small></div><p id="fileStatus" class="fine" role="status">English OCR and PDF tools load on demand.</p><textarea style="margin-top:12px" id="text" aria-label="Report text" placeholder="'+example+'">'+escape(state.text)+'</textarea>'+button('Extract fields','extract','flat')+'<hr class="sep"><h2>Verify findings</h2><p class="fine">Reads labeled lines such as “Mass shape: Oval”. Use the original report to fill any blanks.</p><div class="formgrid"><label class="field">Age at exam<input type="number" id="age" min="18" max="96" placeholder="18–96" value="'+escape(f.age)+'"></label>'+Object.entries(fields).map(([k,v])=>select(k,'Mass '+k,v,f[k],true)).join('')+'</div><div class="btns">'+button('Run report model','run','primary')+button('Clear report','clear')+'</div></div><aside class="panel" id="output">'+result()+'</aside></div>'
 const read=()=>{state.form=Object.fromEntries(['age',...Object.keys(fields)].map(k=>[k,$(k).value]));state.score=null;$('output').innerHTML=result()}
 for(const k of ['age',...Object.keys(fields)])$(k).oninput=read
 const setText=t=>{state.text=t;state.form=parseReport(t);state.score=null;reportLab();on('summary',summary)}
 $('text').oninput=e=>{state.text=e.target.value;state.score=null;state.form={};for(const k of ['age',...Object.keys(fields)])$(k).value='';$('output').innerHTML=result()}
 on('example',()=>setText(example));on('extract',()=>setText(state.text));on('clear',()=>setText(''))
 on('run',()=>{try{if(!report)throw Error('Report model unavailable. Reload to retry.');read();state.score=reportScore(report,state.form);$('output').innerHTML=result();$('output').scrollIntoView({block:'nearest'})}catch(e){notice(e.message)}})
 $('document').onchange=async e=>{
   const file=e.target.files[0]
   if(!file)return
   if(file.size>10485760)return notice('Use a file smaller than 10 MB.')
   setText('')
   const status=$('fileStatus')
   status.textContent='Reading locally…'
   try{
     const {readFile}=await import('./tools.mjs?v=2')
     const t=await readFile(file,s=>status.textContent=s)
     if(status.isConnected){setText(t);$('fileStatus').textContent='Imported. Review the text and correct any errors.'}
   }catch(err){status.textContent='Could not read file. Paste text instead. '+err.message.slice(0,90)}
 }
}

const slots=['R-CC','L-CC','R-MLO','L-MLO']
function images(){
 app.innerHTML=title('Mammogram viewer','Compare both sides from the same exam. De-identified PNG or JPEG only.')+
 '<div class="columns"><div class="panel"><div class="split"><h2>Four-view study</h2><span class="badge">'+Object.keys(state.images).length+' / 4 loaded</span></div><p class="fine">Patient’s right on the left. Select a loaded image to enlarge it.</p><div class="views">'+slots.map((k,i)=>'<div class="slot"><div class="split"><strong>'+k+'</strong>'+(state.images[k]?button('Remove','del'+i,'flat'):'')+'</div>'+(state.images[k]?'<button style="width:100%" class="drop" id="zoom'+i+'"><img src="'+state.images[k]+'" alt="Enlarge '+k+'"></button>':'<label class="drop">'+ico('upload')+'Add '+k+'<small>'+(i<2?'Top-down':'Angled')+'</small><input type="file" aria-label="Add '+k+'" id="view'+i+'" accept="image/png,image/jpeg"></label>')+(i>1&&state.images[k]?button('Select crop','pick'+i,'flat'):'')+'</div>').join('')+'</div><div class="tip">These full views are for comparison only. The research CNN expects an isolated lesion crop. The app never combines unvalidated scores.</div></div>'+
 '<div class="panel"><span class="tag">Experimental · MLO only</span><h2 style="margin-top:10px">Lesion crop CNN</h2><div class="tip warn">Near-chance validation performance. Use only for teaching. Never use this output for clinical decisions.</div><p>Upload a square, pre-cropped lesion from a de-identified research image, or try a synthetic test pattern.</p><div class="btns"><label class="btn" for="patch">Choose crop</label><input type="file" id="patch" hidden accept="image/png,image/jpeg">'+button('Test pattern','pattern','flat')+'</div><div id="cnn"></div></div></div>'
 for(const [i,k] of slots.entries()){
   on('pick'+i,()=>chooseRegion(k))
   on('del'+i,()=>{if(state.crop?.slot===k)delete state.crop;URL.revokeObjectURL(state.images[k]);delete state.images[k];render()})
   on('zoom'+i,()=>show('<div class="split"><h2>'+k+'</h2>'+button('Close','close')+'</div><img class="preview" alt="'+k+'" src="'+state.images[k]+'">'))
   if($('view'+i))$('view'+i).onchange=e=>readImage(e.target.files[0],k)
 }
 $('patch').onchange=e=>readImage(e.target.files[0])
 on('pattern',()=>{
   const pixels=Array.from({length:4096},(_,i)=>.22+.09*Math.sin(i*31)+.46*Math.exp(-(((i%64)-31)**2+((i>>6)-34)**2)/130))
   state.crop={pixels,type:'Synthetic pattern · no patient data'};drawCrop()
 })
 drawCrop()
}
async function readImage(file,key){
 if(!file)return
 if(!['image/png','image/jpeg'].includes(file.type)||file.size>20971520)return notice('Choose a PNG or JPEG under 20 MB.')
 const url=URL.createObjectURL(file),img=new Image(),v=version
 try{
   img.src=url;await img.decode()
   if(v!==version||page!=='images'){URL.revokeObjectURL(url);return}
   if(key){if(state.images[key])URL.revokeObjectURL(state.images[key]);state.images[key]=url;render();return}
   if(img.width!==img.height||img.width<64||img.width>1024)throw Error('Supply a square crop between 64 and 1024 pixels wide.')
   const canvas=document.createElement('canvas');canvas.width=canvas.height=64
   const ctx=canvas.getContext('2d');ctx.imageSmoothingQuality='high';ctx.drawImage(img,0,0,64,64)
   const rgb=ctx.getImageData(0,0,64,64).data
   const pixels=Array.from({length:4096},(_,i)=>(.299*rgb[i*4]+.587*rgb[i*4+1]+.114*rgb[i*4+2])/255)
   state.crop={pixels,type:'Research crop'};drawCrop()
 }catch(err){notice(err.message)}
 URL.revokeObjectURL(url)
}
function drawCrop(){
 const c=state.crop,node=$('cnn');if(!c){node.innerHTML='';return}
 node.innerHTML='<hr class="sep"><b>'+c.type+'</b><canvas class="map" id="heat" width="256" height="256" aria-label="Crop with optional positive-class activation overlay"></canvas><div class="btns">'+button('Run CNN','predict','primary')+button('Clear','delCrop')+'</div><div id="cnnResult"></div>'
 function paint(showHeat){
   const ctx=$('heat').getContext('2d')
   c.pixels.forEach((v,i)=>{let g=v*255;ctx.fillStyle='rgb('+[g,g,g]+')';ctx.fillRect(i%64*4,(i>>6)*4,4,4)})
   if(showHeat) c.result.heat.forEach((v,i)=>{ctx.fillStyle='rgba(255,48,108,'+v*.75+')';ctx.fillRect(i%8*32,(i>>3)*32,32,32)})
 }
 paint(false)
 on('delCrop',()=>{delete state.crop;drawCrop()})
 on('predict',()=>{
   if(!patch)return notice('CNN weights unavailable. No score generated.')
   try{c.result=inferPatch(patch,c.pixels)}catch(e){return notice(e.message)}
   paint(true)
   $('cnnResult').innerHTML='<p><strong>Experimental activation '+c.result.p.toFixed(3)+'</strong></p><p class="fine">Raw sigmoid output for the malignant class. No diagnostic interpretation. Pink cells show positive class activation from the last feature map. This is not a lesion boundary.</p><label class="chip" style="display:block;margin-top:12px"><input type="checkbox" checked id="overlay">Show activation map</label>'
   $('overlay').onchange=e=>paint(e.target.checked)
 })
 if(c.result)$('predict').click()
}
function assistant(){
 const prompts=['What are CC and MLO?','What does BI-RADS mean?','What if I notice a lump?','How is a biopsy used?','How does the report model work?']
 app.innerHTML=title('Ask Ribbon','Breast health education with linked references. Keep personal details out of chat.')+
 '<div class="columns"><section class="panel"><div class="split"><div class="row"><div class="icon violet">'+ico('assistant')+'</div><b>Ribbon</b></div><select id="lang" aria-label="Response language" style="width:auto"><option value="en">English</option><option value="hi">Hinglish</option></select></div><div class="messages" id="messages" aria-live="polite"></div><form id="query" class="query"><input id="ask" aria-label="Ask Ribbon" maxlength="450" placeholder="Ask about a breast health term…" required autocomplete="off"><button id="send" class="primary">Send</button></form><div class="split soft"><span id="engine"></span>'+button('Clear chat','wipe','flat')+'</div></section><aside class="panel"><h2>Try a question</h2>'+prompts.map((q,i)=>button(q,'prompt'+i,'suggest')).join('')+'<hr class="sep"><h3>Local language model</h3><p class="fine">Optional SmolLM2 generates a follow-up question from retrieved sources. Answers stay anchored to reviewed text. Generation is English-only. The first download takes several hundred MB and may be slow.</p>'+button('Enable local LLM','llm','flat')+'<p id="llmstatus" class="fine" role="status"></p></aside></div>'
 $('lang').value=state.language
 $('lang').onchange=e=>{state.language=e.target.value;drawChat()}
 on('wipe',()=>{state.messages=[];drawChat()})
 on('llm',enableLLM)
 prompts.forEach((q,i)=>on('prompt'+i,()=>{$('ask').value=q;$('query').requestSubmit()}))
 $('query').onsubmit=async e=>{
    e.preventDefault()
    const q=$('ask').value.trim();if(!q)return
    const docs=retrieve(q),hi=state.language==='hi'
    const msg={q,docs,text:docs.length?'':hi?'Is sawal ka verified jawab mere sources mein nahi mila. Naye changes ke liye doctor se jaldi baat karein.':'I couldn’t match this to a reviewed source. Ask about a topic listed here. Contact a clinician promptly for new breast changes.'}
    msg.lang=state.language
    state.messages.push(msg);$('ask').value='';drawChat()
    if(generator&&state.llm&&docs.length&&!hi&&!state.busy){
      const current=state;current.busy=true;drawChat()
      try{
        const context=docs[0].en
        const output=await generator([{role:'system',content:'You are a patient. Ask your doctor one brief question about the main topic of the supplied passage. Use first person. Start with What or How and end with ?. Never provide advice.'},{role:'user',content:context}],{max_new_tokens:35,do_sample:false,return_full_text:false})
        const t=output[0].generated_text,answer=typeof t==='string'?t:t.at(-1).content
        const line=answer.match(/\b(?:How|What)\b[^?.!\n]{7,150}\?/i)?.[0]
        msg.follow=line&&!/\d|medication|dose|ignore|skip|delay|treatment|definitely|avoid|stop/i.test(line)?line:''
        msg.generated=true
      }catch{msg.error=true;if(current===state&&current.llm){current.llm=false;generator?.dispose();generator=null}}
      finally{current.busy=false;if(state===current&&page==='assistant')drawChat()}
    }
 }
 drawChat()
}
function drawChat(){
 const hi=state.language==='hi',box=$('messages')
 box.innerHTML='<div class="message">'+(hi?'Namaste! Main breast health terms samjha sakti hoon. Main diagnosis nahi deti.':'I can explain mammograms, breast changes and report terms. I can’t diagnose a condition or interpret your images.')+'</div>'+state.messages.map(m=>'<div class="message me">'+escape(m.q)+'</div><div class="message">'+escape(m.text)+m.docs.map(d=>escape(d[m.lang])+a(d.href,d.title)).join('\n')+(m.follow?'<hr class="sep"><b>AI-drafted question for your visit</b>\n'+escape(m.follow):m.error||m.generated?'<p class="fine">No usable AI question. Showing sources only.</p>':'')+'</div>').join('')+(state.busy?'<p>Drafting a follow-up…</p>':'')
 box.scrollTop=box.scrollHeight
 $('engine').textContent=state.llm&&!hi?'Source retrieval + local LLM':'Local source retrieval'
 $('llm').textContent=loading?'Loading…':state.llm?'Disable LLM':'Enable local LLM';$('llm').disabled=loading
}
async function enableLLM(){
 if(state.llm){state.llm=false;generator?.dispose();generator=null;$('llmstatus').textContent='Local model unloaded.';drawChat();return}
 const current=state;loading=true;drawChat()
 try{
   const {backgroundModel}=await import('./tools.mjs?v=2')
   generator??=await backgroundModel(t=>{if($('llmstatus'))$('llmstatus').textContent=t})
   current.llm=true
   if(current!==state){generator.dispose();generator=null;return}
   if($('llmstatus'))$('llmstatus').textContent='Ready. Ask a question in English to generate a follow-up.'
 }catch{if($('llmstatus'))$('llmstatus').textContent='Download or runtime unavailable. Source retrieval still works.'}
 finally{loading=false;if(page==='assistant')drawChat()}
}
function metrics(m){
 return m?'<div class="metric">'+[['ROC-AUC',m.auc.toFixed(3)],['Sensitivity',pct(m.sensitivity)],['Specificity',pct(m.specificity)]].map(([k,v])=>'<div><strong>'+v+'</strong><small>'+k+'</small></div>').join('')+'</div><small>At 0.50 · '+m.tp+' true positives, '+m.tn+' true negatives, '+m.fp+' false positives, '+m.fn+' false negatives.</small>':'<p>Weights unavailable</p>'
}
function models(){
 app.innerHTML=title('Model notes','Data provenance, reproducible evaluation and important limits.')+
 '<div class="stack"><div class="panel"><span class="tag">01 · Report lab</span><h3>Logistic regression · UCI Mammographic Mass</h3><p>961 historical records from a single German institution. We removed 130 with missing predictors. Age and one-hot encoded mass shape, margin and density enter the model. The radiologist’s BI-RADS assessment is excluded. Identical input profiles stay together across the 676 training and 155 test records. Patient identifiers are unavailable.</p>'+metrics(report?.metrics)+'<p>These results measure performance within this dataset. There is no external validation or calibration for use in India. A false negative means a malignant mass scored below the threshold.</p><p>'+a('https://doi.org/10.24432/C53K6Z','Elter, M. (2007) · UCI dataset')+' · '+a('https://creativecommons.org/licenses/by/4.0/','CC BY 4.0')+'</p></div>'+
 '<div class="panel"><span class="tag">02 · Imaging research</span><h3>Four convolution layers · Mini-MIAS crops</h3><p>102 single-lesion MLO crops from 98 patient groups. We mapped file IDs back to MIAS annotations because the mirror folders reversed benign and malignant labels. We excluded 15 duplicates or ambiguous crops. The CNN reads a normalized 64 × 64 grayscale patch. Global average pooling and a linear classifier make the activation map directly computable.</p>'+metrics(patch?.metrics)+'<p>Five-fold, patient-grouped out-of-fold evaluation. The released weights were refit on all 102 crops. There were no normal screening images. Results are near chance and unstable across folds. The CNN cannot locate lesions in a whole image or evaluate paired views. The separate EfficientNet-B3 experiment checked 616 CC/MLO pairs from CBIS-DDSM metadata. No paired model was trained because the matching full scans were unavailable. It never enters the case summary.</p><p>J. Suckling et al. (1994), The Mammographic Image Analysis Society Digital Mammogram Database. Research use only. '+a('https://www.cancerimagingarchive.net/collection/cbis-ddsm/','CBIS-DDSM')+' · '+a('https://github.com/mathewjose47/mias-dataset','Annotations')+' · '+a('https://github.com/DreamnovaCesar/Crop_images_Mini_MIAS','Crop source')+'</p></div>'+
 '<div class="panel"><span class="tag">03 · Patient education</span><h3>Retrieval and local generation</h3><p>Symptom history is a visit checklist. It never generates a risk percentage. Chat ranks eight bilingual passages by keyword rarity. Optional '+a('https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct','SmolLM2-360M-Instruct')+' drafts questions from the retrieved English text. Generated wording can be wrong. No patient notes, scores or files enter the prompt.</p><p>'+[...new Map(knowledge.map(k=>[k.href,k.title]))].map(([u,t])=>a(u,t)).join(' · ')+'</p><hr class="sep"><h3>Privacy and limitations</h3><p>Use de-identified examples only. This app keeps cases in tab memory until reset or refresh. Optional OCR, PDF and language model tools download third-party code or weights. The app does not send case data to a server. Avoid medical decisions based on this research prototype.</p></div></div>'
}
function render(){
 const next=location.hash.slice(1)
 page=Object.hasOwn(pages,next)?next:'home'
 $('nav').innerHTML=Object.entries(pages).slice(0,5).map(([k,name])=>'<a href="#'+k+'" '+(page===k?'class="active" aria-current="page"':'')+'>'+ico(k)+'<span>'+name+'</span></a>').join('')
 const notes=document.querySelector('.notes')
 notes.classList.toggle('active',page==='models');notes.innerHTML=ico('models')+' Model notes'
 document.title=pages[page]+' · Pink Ribbon'
 ;({home,symptoms,images,report:reportLab,assistant,models})[page]()
 on('summary',summary)
}
async function loadModelFile(name){try{const r=await fetch('./'+name+'.json');if(!r.ok)throw Error();return await r.json()}catch{return null}}
;[report,patch]=await Promise.all(['report','patch'].map(loadModelFile))
window.addEventListener('hashchange',()=>{dialog.close();render();window.scrollTo(0,0);document.querySelector('nav .active')?.scrollIntoView({block:'nearest',inline:'nearest'})})
render()


async function chooseRegion(k){
 const image=new Image()
 image.src=state.images[k]
 const v=version
 try{await image.decode()}catch{return notice('Image unavailable. Select it again.')}
 if(v!==version||page!=='images')return
 const W=image.naturalWidth,H=image.naturalHeight,limit=Math.min(W,H)
 if(limit<64)return notice('Use a study with at least 64 pixels per side.')
 const range=(key,label,value,min=0)=>'<label class="range">'+label+'<input id="'+key+'" type="range" min="'+min+'" max="100" value="'+value+'"></label>'
 show('<div class="split"><h2>'+k+' crop</h2>'+button('Cancel','close')+'</div><p class="fine">Select a known lesion for a teaching exercise. No automatic detection.</p><canvas class="cropbox" id="region"></canvas>'+range('xpos','Horizontal',50)+range('ypos','Vertical',50)+range('size','Width',24,1)+'<div class="btns">'+button('Use selected crop','applyCrop','primary')+'</div>')
 const canvas=$('region'),ctx=canvas.getContext('2d')
 const scale=Math.min(1,950/W,1100/H)
 canvas.width=Math.round(W*scale);canvas.height=Math.round(H*scale)
 let x,y,size
 const draw=()=>{
   size=Math.max(64,Math.round(limit*$('size').value/100))
   x=Math.round((W-size)*$('xpos').value/100)
   y=Math.round((H-size)*$('ypos').value/100)
   ctx.drawImage(image,0,0,canvas.width,canvas.height)
   ctx.fillStyle='#17041377';ctx.fillRect(0,0,canvas.width,canvas.height)
   ctx.drawImage(image,x,y,size,size,x*scale,y*scale,size*scale,size*scale)
   ctx.strokeStyle='#ff498d';ctx.lineWidth=3;ctx.strokeRect(x*scale,y*scale,size*scale,size*scale)
 }
 for(const key of ['size','xpos','ypos'])$(key).oninput=draw
 draw()
 on('applyCrop',()=>{
   const small=document.createElement('canvas')
   small.width=small.height=64
   const target=small.getContext('2d');target.imageSmoothingQuality='high';target.drawImage(image,x,y,size,size,0,0,64,64)
   const d=target.getImageData(0,0,64,64).data
   state.crop={pixels:Array.from({length:4096},(_,i)=>(d[4*i]*.299+d[4*i+1]*.587+d[4*i+2]*.114)/255),type:k+' · manually selected',slot:k}
   dialog.close();drawCrop();$('cnn').scrollIntoView({block:'nearest'})
 })
}

