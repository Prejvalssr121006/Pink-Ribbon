export const fields={shape:['Round','Oval','Lobular','Irregular'],margin:['Circumscribed','Microlobulated','Obscured','Ill-defined','Spiculated'],density:['High','Iso','Low','Fat-containing']}
export function reportScore(m,d){
  if(!Number.isInteger(+d.age)|| +d.age<18|| +d.age>96)throw Error('Check the age in the report (18–96).')
  const parts={age:m.ageWeight*(+d.age-m.ageMean)/m.ageSD}
  for(const [k,list] of Object.entries(fields)){
    if(!Number.isInteger(+d[k])||+d[k]<1||+d[k]>list.length)throw Error('Review all four fields first.')
    parts[k]=m[k][+d[k]]
  }
  return {parts,p:1/(1+Math.exp(-Object.values(parts).reduce((x,y)=>x+y,m.intercept)))}
}
export function parseReport(t){
  const result={age:t.match(/\bage\s*[:=-]?\s*(\d{2})\b/i)?.[1]||''}
  for(const [key,words] of Object.entries(fields)){
    const group=t.match(new RegExp('(?:^|[\\n.;])\\s*(?:mass\\s+)?'+key+'s?\\s*[:=\\-]\\s*([^.;\\n]+)','i'))?.[1]?.trim().toLowerCase()
    const code=words.findIndex(w=>w.toLowerCase()===group)+1
    result[key]=code?String(code):''
  }
  return result
}
export function inferPatch(model,pixels){
  if(pixels.length!==4096||!pixels.every(n=>Number.isFinite(n)&&n>=0&&n<=1))throw Error('Invalid image input')
  let x=Float32Array.from(pixels), n=64, channels=1
  const mean=x.reduce((a,b)=>a+b,0)/4096, sd=Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/4096)
  if(sd<.005)throw Error('Image has too little contrast. Use a valid lesion crop.')
  x=x.map(a=>(a-mean)/Math.max(.04,sd))
  const layers=model.weights
  for(let i=0;i<4;i++){
    const {w,b}=layers[i], dim=n*n, out=new Float32Array(b.length*dim)
    for(let o=0;o<b.length;o++){
      out.fill(b[o],o*dim,(o+1)*dim)
      for(let c=0;c<channels;c++)for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
        const k=w[(o*channels+c)*9+dy*3+dx+4]
        for(let row=Math.max(0,-dy);row<n-Math.max(0,dy);row++){
          const start=row*n+Math.max(0,-dx),end=row*n+n-Math.max(0,dx)
          for(let j=start;j<end;j++)out[o*dim+j]+=x[c*dim+j+dy*n+dx]*k
        }
      }
    }
    channels=b.length
    if(i===3){x=out.map(a=>Math.max(a,0));break}
    n/=2;x=new Float32Array(channels*n*n)
    for(let c=0;c<channels;c++)for(let a=0;a<n;a++)for(let j=0;j<n;j++){
      const k=c*dim+a*4*n+2*j
      x[(c*n+a)*n+j]=Math.max(0,out[k],out[k+1],out[k+2*n],out[k+2*n+1])
    }
  }
  const heat=new Float32Array(64), head=layers[4]
  for(let i=0;i<x.length;i++)heat[i%64]+=x[i]*head.w[i>>6]
  const logit=head.b[0]+heat.reduce((a,b)=>a+b,0)/64
  return {p:1/(1+Math.exp(-logit)),heat:heat.map(v=>Math.max(0,v)/Math.max(.00001,...heat))}
}
const nci='https://www.cancer.gov/types/breast/'
const sources={
  symptom:['NCI · Breast changes',nci+'symptoms'],
  exam:['NCI · Diagnosis',nci+'diagnosis'],
  scan:['NCI · Mammograms',nci+'screening/mammograms'],
  view:['NHS · Standard projections','https://www.gov.uk/government/publications/breast-screening-guidance-on-implementation-of-ionising-radiation-medical-exposure-regulations-2017/example-of-a-standard-examination-protocol'],
  study:['UCI · Mammographic Mass','https://doi.org/10.24432/C53K6Z'],
  risk:['NCI · Risk assessment','https://bcrisktool.cancer.gov/']
}
export const knowledge=[
 ['symptom','lump lumps pain painful swelling thickening symptoms changes skin nipple discharge retraction armpit breast gaanth ganth dard sujan gath redness dimpling','A new lump, underarm swelling, nipple change, unusual discharge or skin dimpling deserves a prompt clinical check, even after a normal screening result. Many changes have benign causes.','Nayi gaanth, bagal mein sujan, nipple se discharge ya skin mein badlav ho to jaldi doctor se check karayein, chahe recent screening normal thi.'],
 ['exam','biopsy biopsies pathology needle sampling tissue diagnosis confirm malignant benign cancer hai cancerous test results','A biopsy takes cells or tissue for a pathologist to examine. It is how breast cancer is confirmed. A symptom list, scan score or chatbot cannot confirm or rule it out.','Biopsy mein pathologist cells ya tissue check karte hain. Symptoms ya app ka score cancer confirm ya rule out nahi kar sakta.'],
 ['view','cc mlo four views view angles craniocaudal oblique bilateral','CC is a top-down view and MLO is angled. A standard bilateral screening exam takes both views of each breast, usually four images.','CC upar se aur MLO angle se liya jaata hai. Dono breasts ke do-do views se aam taur par chaar images milti hain.'],
 ['scan','mammogram mammograms mammography screening diagnostic scan xray imaging follow','A mammogram is an X-ray of the breast. Screening looks for changes before symptoms. A diagnostic mammogram investigates a symptom or a finding from screening.','Mammogram breast ka X-ray hai. Screening symptoms se pehle hoti hai. Diagnostic mammogram kisi symptom ya finding ko investigate karta hai.'],
 ['scan','birads category categories assessment report classification','BI-RADS is a radiologist’s assessment category. A 0 means more imaging is needed. A 1 or 2 generally means routine screening. A 3 usually needs short-term follow-up. A 4 or 5 warrants discussion of biopsy. A 6 means cancer was already confirmed by biopsy. Follow the report’s instructions.','BI-RADS report ki category hai. 0 mein aur imaging, 1–2 mein routine screening, 3 mein follow-up, 4–5 mein biopsy par discussion hota hai. 6 mein biopsy se cancer confirm ho chuka hai. Apni report ke instructions follow karein.'],
 ['scan','dense density tissue breasts fibrous fatty','Breast density describes the mix of glandular, fibrous and fatty tissue on a mammogram. Dense tissue can make findings harder to see. Ask your clinician what your report means for screening.','Breast density mein alag tissues ka proportion dekha jaata hai. Dense tissue mein findings dekhna mushkil ho sakta hai.'],
 ['study','mass density margin margins shape oval round spiculated report model logistic regression score UCI','The report model uses age and three descriptions of a specific mass. Shape describes its outline, margin its edge and mass density its appearance relative to nearby tissue. Overall breast density is a different field.','Report model age, mass ka shape, uska edge aur mass density leta hai. Poori breast ki density alag field hai.'],
 ['risk','family history relative mother risk future factors genetics age','Family history can affect future risk. A risk estimate for a population over time cannot tell whether a particular lump is cancer. Discuss family history with a clinician.','Family history future risk ko affect kar sakti hai. Isse kisi gaanth ka diagnosis nahi hota. Family history doctor ko batayein.']
].map(([src,tags,en,hi])=>({tags:tags.toLowerCase().split(' '),en,hi,title:sources[src][0],href:sources[src][1]}))
export function retrieve(question){
  const tokens=new Set(question.toLowerCase().replace(/bi[\s-]*rads/g,'birads').match(/[a-z]+/g)||[])
  const docs=knowledge.map(d=>({...d,score:d.tags.reduce((s,t)=>s+(tokens.has(t)?Math.log(1+knowledge.length/knowledge.filter(o=>o.tags.includes(t)).length):0),0)}))
  return docs.filter(d=>d.score>0).sort((a,b)=>b.score-a.score).slice(0,2)
}
