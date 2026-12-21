import {timing} from './Credits'
import Pipeline from './Pipeline'
import {useState,useRef,useEffect} from 'react'
import './workflow.css'
type R=Record<string,any>
const labels:R={temporal_cnn:'CNN temporel',temporal_lstm:'Mémoire LSTM','5m':'CNN 5 min','1h':'CNN 1 h','4h':'CNN 4 h',cross_attention:'Attention',film_layer:'FiLM',portfolio_proj:'Portefeuille',context_proj:'Contexte',s1_proj:'System One',fusion:'Fusion 311',forward_predictor:'Prévision',budget_project:'Budget',level_project:'Niveaux',mlp:'MLP',head:'Sortie'}
const fmt=(v:number,n=2)=>Number.isFinite(v)?v.toFixed(n).replace('.',','):'—'
const acts=['WAIT','ENTER','HOLD','EXIT']
export default function Workflow({x,d,idx,paused,meaning}:{x:R,d:R,idx:R,paused:boolean,meaning:string}){
 const [key,K]=useState('pi_cross_attention'),[hold,H]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches)
 const prev=useRef(x.s),[jump,J]=useState(0)
 useEffect(()=>{J(Math.max(0,x.s-prev.current));prev.current=x.s},[x.s])
 const f=x.flow||{},b=x.b,u=idx.updates.at(-1)||{},stop=hold
 const trail=d.events.filter((a:R)=>a.s<=x.s).slice(-64)
 const free=trail.filter((a:R)=>a.free).length
 const e=f.logits?.map((v:number,i:number)=>x.m[i]?Math.exp(v-Math.max(...f.logits.filter((_:number,j:number)=>x.m[j]))):0)||[]
 const p=e.map((v:number)=>v/e.reduce((a:number,z:number)=>a+z,0))
 const h=x.free&&p.length?-p.reduce((a:number,v:number)=>a+(v?v*Math.log2(v):0),0):null
 const credits=Math.round(b[5]*3)
 const history=(k:string,i:number)=>trail.slice(0,-1).map((a:R)=>a.flow?.[k]?.[i]).filter(Number.isFinite).sort((a:number,b:number)=>a-b)
 const med=(k:string,i:number)=>{const a=history(k,i);return a.length>=12?a[Math.floor(a.length/2)]:undefined}
 const nodes=Object.keys(f).filter(k=>/^(pi|vf)_/.test(k))
 const order=nodes.length===32?nodes:['pi','vf'].flatMap(side=>Object.keys(labels).map(k=>side+'_'+k))
 const title=(k:string)=>(k.startsWith('pi')?'Acteur':'Critic')+' · '+labels[k.slice(3)]
 const state=(k:string)=>{
 let t=f[k],ref=med(k,1),gap=med(k,0)
 if(!t)return ['red','Absent']
 if(u.zero?.includes(k))return ['red','Gradient ou poids nul']
 if(ref!=null&&t[1]>Math.max(3*ref,.1))return ['amber','Calcul ralenti']
 if(gap!=null&&t[0]>Math.max(3*gap,.1))return ['amber','Intervalle long']
 return ['mint','Mesuré']}
 const unit=(k:string,i:number)=>fmt(f[k]?.[i],3)+' ms'
 return <section className={'wf '+(stop?'still':'')}>
 <div className="wfTop"><strong>Flux de décision <em>#{x.s}</em></strong><span>{paused?'Relecture · données figées':idx.done?'Terminé · relecture':'Suivi · 4 s'+(jump?' · +'+jump+' pas':'')}</span><button onClick={()=>H(!hold)}>{hold?'Animer':'Pause animation'}</button></div>
 <Pipeline trail={trail} x={x} f={f} u={u} labels={labels} state={state} meaning={meaning} credits={credits} stop={stop} select={K} h={h}/>
 <div className="wfTop"><strong>Inférence {fmt(f.inference)} ms · {nodes.length}/32 modules</strong><span className="mint">● Mesuré</span><span className="amber">● Contrainte ou délai</span><span className="red">● Alerte ou perte</span><span>Retour {fmt(x.r,5)} $</span></div>
 <div className="wfDetail"><b>{title(key)}</b><span className={state(key)[0]}>{state(key)[1]}</span><span>Depuis l’appel précédent {unit(key,0)}</span><span>Calcul {unit(key,1)}</span><span>Médiane {fmt(med(key,1),3)} ms</span><span>Dernier lot global #{u.step||'—'} · gradient {u.module_grad?.[key]?.toExponential(2)??'—'} · Δ poids {u.module_delta?.[key]?.toExponential(2)??'—'}</span></div>
 <div className="wfSplit"><div><strong>Politique après masque</strong>{acts.map((a,i)=><div className="wfProb" key={a}><span>{a}</span><progress max={1} value={p[i]||0}/><b>{x.m[i]?fmt(p[i]*100,2)+' %':'Masquée'}</b></div>)}
 <span>{h===null?'Choix unique · entropie non interprétable':h<.1?'Faible diversité sur ce pas · H '+fmt(h,3):'Entropie normalisée '+fmt(h,3)} · {free}/{trail.length} choix libres</span></div>
 <div><strong>Énergie d’action · crédits disponibles avant décision</strong><div className="wfSlots">{[1,2,3].map(i=><i key={i} className={i<=credits?'on':''}/>)}<b>{credits} / 3</b></div>
 <div>{Math.round(b[6]*3)} clos · {b[14]} engagé · renouvellement {timing(d,x).renew}</div>
 <div>Routage {x.route??'—'} · tentative {x.attempt==null?'—':x.attempt?'oui':'non'} · {x.result??'—'}</div>
 <div className={x.rej?'red':credits?'mint':'amber'}>{x.rej?'Rejet enregistré':b[4]?'Protection de risque':b[14]?'Crédit engagé':!credits?'3 cycles clos':meaning} · DD {fmt(b[2]*100)} % / 40 %</div></div></div>
 <details><summary>Lire les vitesses et les alertes · rotation équilibrée active</summary>Temps muraux par appel. L’intervalle inclut les opérations intermédiaires depuis l’appel précédent. Les branches ne sont pas toutes reliées en série. Les flèches représentent les dépendances. Les barres indiquent le délai entre la fin du module source et le début du destinataire, calculs intermédiaires compris. Depuis Observation, le délai part du début de l’inférence. Un cadre pointillé indique uniquement le temps de calcul du destinataire. Les points creux suivent le chemin logique à vitesse illustrative, y compris le retour PPO par lot. Les points pleins utilisent les classes de délai. Les animations illustrent le calcul et ne comptent pas les messages. En relecture, les données restent figées. Seuils visuels fixes, sans diagnostic automatique de panne. P95 couvre 95 % des mesures sur 64 pas au maximum. Les temps Acteur et Critic additionnent leurs appels instrumentés. Les intervalles suivent l’ordre d’exécution et ne mesurent pas le transfert entre deux nœuds. Orange au-delà de 3 × la médiane des 12 à 63 pas précédents de cet épisode et de 0,1 ms. Rouge si mesure manquante ou groupe signalé au dernier lot global. La perte d’information économique ne se déduit pas des temps ou des gradients. Attention actuelle à deux résumés lents. Bougies imbriquées expérimentales hors réseau. Les crédits représentent les cycles disponibles, sans mesure électrique.</details>
 </section>}
