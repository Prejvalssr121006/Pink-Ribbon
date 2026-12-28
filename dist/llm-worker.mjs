import {loadModel} from './tools.mjs?v=2'
let model
self.onmessage=async ({data})=>{
  try{
    if(data.init){
      model=await loadModel(progress=>self.postMessage({progress}))
      self.postMessage({ready:true})
    }else{
      const output=await model(data.messages,data.options)
      self.postMessage({output})
    }
  }catch(e){self.postMessage({error:String(e.message||'Local model unavailable')})}
}
