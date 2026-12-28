async function ocr(image,update){
 if(!window.Tesseract)await new Promise((resolve,reject)=>{
    const s=document.createElement('script')
    s.src='https://cdn.jsdelivr.net/npm/tesseract.js@6.0.1/dist/tesseract.min.js'
    s.onload=resolve;s.onerror=()=>reject(Error('OCR library unavailable.'));document.head.append(s)
 })
 const worker=await window.Tesseract.createWorker('eng',1,{logger:e=>update(e.status+' '+Math.round((e.progress||0)*100)+'%')})
 try{return (await worker.recognize(image)).data.text}finally{await worker.terminate()}
}
export async function readFile(file,update){
 let text=''
 if(/\.txt$/i.test(file.name))text=await file.text()
 else if(/\.pdf$/i.test(file.name)){
   const lib=await import('https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs')
   lib.GlobalWorkerOptions.workerSrc='https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs'
   const pdf=await lib.getDocument({data:await file.arrayBuffer(),isEvalSupported:false}).promise
   try{
     if(pdf.numPages>5)throw Error('Use up to five pages.')
     for(let i=1;i<=pdf.numPages;i++){
       const page=await pdf.getPage(i),data=await page.getTextContent()
       let pageText=data.items.map(t=>t.str+(t.hasEOL?'\n':' ')).join('')
       if(!pageText.trim()){
         const size=page.getViewport({scale:1})
         const viewport=page.getViewport({scale:Math.min(2,2000/Math.max(size.width,size.height))})
         const canvas=document.createElement('canvas')
         canvas.width=viewport.width;canvas.height=viewport.height
         await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise
         pageText=await ocr(canvas,update)
       }
       text+=pageText+'\n'
     }
   }finally{await pdf.destroy()}
 }else if(/^image\/(png|jpeg)$/.test(file.type))text=await ocr(file,update)
 else throw Error('Unsupported format.')
 if(!text.trim()||text.length>50000)throw Error('Use a shorter legible report.')
 return text
}
export async function loadModel(update){
 const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2')
 env.allowLocalModels=false
 env.backends.onnx.wasm.numThreads=1
 return pipeline('text-generation','HuggingFaceTB/SmolLM2-360M-Instruct',{device:'wasm',dtype:'q4',progress_callback:e=>{
   if(e.status==='progress')update('Downloading '+e.file+' · '+Math.round(e.progress)+'%')
   if(e.status==='done')update('Preparing local model…')
 }})
}

export function backgroundModel(progress){
 const w=new Worker(new URL('./llm-worker.mjs',import.meta.url),{type:'module'})
 let pending
 function send(data,deadline){
   if(pending)return Promise.reject(Error('Local model is busy'))
   return new Promise((resolve,reject)=>{
     const timer=setTimeout(()=>{w.terminate();pending=null;reject(Error('Local model timeout'))},deadline)
     pending={resolve,reject,timer}
     w.postMessage(data)
   })
 }
 function finish(error,value){
   if(!pending)return
   clearTimeout(pending.timer)
   if(error)pending.reject(Error(error))
   else pending.resolve(value)
   pending=null
 }
 w.onerror=e=>finish(e.message||'Worker failed')
 w.onmessage=({data})=>{
   if(data.progress){progress(data.progress);return}
   finish(data.error,data.output)
 }
 const ask=(messages,options)=>send({messages,options},90000)
 ask.dispose=()=>{w.terminate();finish('Stopped')}
 return send({init:true},900000).then(()=>ask).catch(e=>{ask.dispose();throw e})
}

